import asyncio
import contextlib
import gzip
import json
import logging
import os
import random
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Iterable, Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit, urlunsplit

import aiohttp
import httpx
from PIL import Image

from datamint.exceptions import (
    AuthenticationError,
    ItemNotFoundError,
    NetworkError,
    PermissionDeniedError,
    ServerError,
    ValidationError,
)
from datamint.utils.env import ensure_asyncio_loop

if TYPE_CHECKING:
    import av

    from datamint.api.client import Api
    from datamint.types import ImagingData

logger = logging.getLogger(__name__)

_PAGE_LIMIT = 5000
_ASYNC_REQUEST_LIMIT = 20
_CONNECTOR_LIMIT = 64
_RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
_MAX_RETRY_AFTER_SECONDS = 30.0


@dataclass
class ApiConfig:
    """Configuration for API client.

    Attributes:
        server_url: Base URL for the API.
        api_key: Optional API key for authentication.
        timeout: Request timeout in seconds.
        max_retries: Maximum number of retries for requests.
        port: Optional port number for the API server.
        verify_ssl: Whether to verify SSL certificates. Default is True.
            Set to False only in development environments with self-signed certificates.
            Can also be a path to a CA bundle file.
    """
    server_url: str
    api_key: str | None = None
    timeout: float = 30.0
    max_retries: int = 3
    port: int | None = None
    verify_ssl: bool | str = True

    @property
    def web_app_url(self) -> str:
        """Get the base URL for the web application."""
        base_url = self.server_url

        # Add port to base_url if specified
        if self.port is not None:
            base_url = f"{self.server_url.rstrip('/')}:{self.port}"

        if base_url.startswith('http://localhost'):
            return 'http://localhost:3000'
        if base_url.startswith('https://stagingapi.datamint.io'):
            return 'https://staging.datamint.io'
        return 'https://app.datamint.io'


def _base_url_with_port(config: ApiConfig) -> str:
    """Return ``config.server_url`` with ``config.port`` applied safely.

    Handles IPv6 literals (``http://[::1]``), URLs with an existing port, and
    URLs with userinfo without blindly splitting on ``:``.
    """
    base_url = config.server_url.rstrip('/').strip()
    if config.port is None:
        return base_url

    parsed = urlsplit(base_url)
    if not parsed.scheme or parsed.hostname is None:
        # Preserve legacy behaviour for non-standard/non-URL server values.
        if ':' in base_url.split('//')[-1]:
            parts = base_url.rsplit(':', 1)
            if parts[1].isdigit():
                return f"{parts[0]}:{config.port}"
            logger.warning(f"Invalid port detected in server_url: {config.server_url}")
            return base_url
        return f"{base_url}:{config.port}"

    host = parsed.hostname
    if ':' in host:
        host = f'[{host}]'

    userinfo = ''
    if parsed.username is not None:
        userinfo = parsed.username
        if parsed.password is not None:
            userinfo += f':{parsed.password}'
        userinfo += '@'

    netloc = f'{userinfo}{host}:{config.port}'
    return urlunsplit((parsed.scheme, netloc, parsed.path.rstrip('/'), '', ''))


class BaseApi:
    """Base class for all API endpoint handlers."""

    def __init__(self,
                 config: ApiConfig,
                 client: httpx.Client | None = None) -> None:
        """Initialize the base API handler.

        Args:
            config: API configuration containing base URL, API key, etc.
            client: Optional HTTP client instance. If None, a new one will be created.
        """
        self.config = config
        self._owns_client = client is None  # Track if we created the client
        self._pid = os.getpid()  # Track PID to detect DataLoader worker forks
        self.client = client or BaseApi._create_client(config)
        self.semaphore = asyncio.Semaphore(_ASYNC_REQUEST_LIMIT)
        self._api_instance: Api | None = None  # Injected by Api class
        self._aiohttp_connector: aiohttp.TCPConnector | None = None
        self._aiohttp_session: aiohttp.ClientSession | None = None
        self._pending_close_task: asyncio.Task | None = None
        ensure_asyncio_loop()

    @staticmethod
    def _create_client(config: ApiConfig) -> httpx.Client:
        """Create and configure HTTP client with authentication and timeouts.

        The client is designed to be long-lived and reused across multiple requests.
        It maintains connection pooling for improved performance.
        """
        headers = {"apikey": config.api_key, 'Authorization': f"Bearer {config.api_key}"} if config.api_key else None

        # Add port to base_url if specified
        base_url = _base_url_with_port(config)

        return httpx.Client(
            base_url=base_url,
            headers=headers,
            timeout=config.timeout,
            verify=config.verify_ssl,
            limits=httpx.Limits(
                max_keepalive_connections=5,
                max_connections=20,
                keepalive_expiry=8
            )
        )

    def _raise_ssl_error(self, original_error: Exception) -> None:
        """Raise a more helpful SSL certificate error with troubleshooting guidance.

        Args:
            original_error: The original SSL-related exception

        Raises:
            NetworkError: With helpful troubleshooting information
        """
        error_msg = (
            f"SSL Certificate verification failed: {original_error}\n\n"
            "This typically happens when Python cannot verify the SSL certificate of the Datamint API.\n\n"
            "Quick fixes:\n"
            "1. Upgrade certifi:\n"
            "   pip install --upgrade certifi\n\n"
            "2. Set environment variables:\n"
            "   export SSL_CERT_FILE=$(python -m certifi)\n"
            "   export REQUESTS_CA_BUNDLE=$(python -m certifi)\n\n"
            "3. Or disable SSL verification (development only):\n"
            "   api = Api(verify_ssl=False)\n\n"
            "For more help, see: https://github.com/SonanceAI/datamint-python-api#-ssl-certificate-troubleshooting"
        )
        raise NetworkError(error_msg) from original_error

    def _create_aiohttp_connector(self, force_close: bool = False, limit: int = _CONNECTOR_LIMIT) -> aiohttp.TCPConnector:
        """Create aiohttp connector with SSL configuration.

        Args:
            force_close: Whether to force close connections (disable keep-alive)
            limit: Maximum number of simultaneous TCP connections in the pool.

        Returns:
            Configured TCPConnector for aiohttp sessions.
        """
        import ssl

        import certifi

        ttl_dns_cache = 300
        connector_kwargs: dict = {
            'limit': limit,
            'ttl_dns_cache': ttl_dns_cache,
            'force_close': force_close,
            'enable_cleanup_closed': True,
        }
        if not force_close:
            connector_kwargs['keepalive_timeout'] = 30.0

        if self.config.verify_ssl is False:
            # Disable SSL verification (not recommended for production)
            return aiohttp.TCPConnector(ssl=False, **connector_kwargs)
        elif isinstance(self.config.verify_ssl, str):
            # Use custom CA bundle
            ssl_context = ssl.create_default_context(cafile=self.config.verify_ssl)
            return aiohttp.TCPConnector(ssl=ssl_context, **connector_kwargs)
        else:
            # Use certifi's CA bundle (default behavior)
            ssl_context = ssl.create_default_context(cafile=certifi.where())
            return aiohttp.TCPConnector(ssl=ssl_context, **connector_kwargs)

    def _get_aiohttp_session(self) -> aiohttp.ClientSession:
        """Get or create a shared aiohttp session for this API instance.

        Creating/closing a new TLS connection for each upload can cause intermittent
        connection shutdown timeouts in long-running processes (notably notebooks).
        Reusing a single session keeps connections healthy and avoids excessive churn.
        """
        self._ensure_client_fresh()

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        session = self._aiohttp_session
        if session is not None and not session.closed:
            session_loop = getattr(session, '_loop', None)
            if (
                session_loop is not None
                and not session_loop.is_closed()
                and (running_loop is None or session_loop is running_loop)
            ):
                return session
            logger.debug(
                "Discarding cached aiohttp session bound to a closed or different event loop."
            )

        # (Re)create connector and session bound to the current event loop.
        self._aiohttp_connector = self._create_aiohttp_connector(force_close=False)
        timeout = aiohttp.ClientTimeout(total=self.config.timeout)
        self._aiohttp_session = aiohttp.ClientSession(connector=self._aiohttp_connector, timeout=timeout)
        return self._aiohttp_session

    def _get_event_loop(self) -> asyncio.AbstractEventLoop:
        """Return the running event loop, the shared session's loop, or a new loop."""
        try:
            return asyncio.get_running_loop()
        except RuntimeError:
            pass
        if self._aiohttp_session is not None and not self._aiohttp_session.closed:
            loop = getattr(self._aiohttp_session, '_loop', None)
            if loop is not None and not loop.is_closed():
                return loop
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop

    def _close_aiohttp_session(self) -> None:
        """Close the shared aiohttp session if it exists.

        This is best-effort; in environments with a running loop we rely on
        `nest_asyncio` (enabled via `ensure_asyncio_loop`) to allow nested runs.
        """
        session = self._aiohttp_session
        if session is None or session.closed:
            self._aiohttp_session = None
            self._aiohttp_connector = None
            return

        session_loop = getattr(session, '_loop', None)
        if session_loop is not None and session_loop.is_closed():
            # The session belongs to an event loop that has already been
            # closed; it can no longer be awaited, so just drop references.
            self._aiohttp_session = None
            self._aiohttp_connector = None
            return

        ensure_asyncio_loop()
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        loop = session_loop or running_loop
        if loop is None:
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

        try:
            if running_loop is loop:
                # We're on the session's running loop, so schedule the close.
                self._pending_close_task = loop.create_task(session.close())
                self._pending_close_task.add_done_callback(lambda _: setattr(self, '_pending_close_task', None))
            else:
                loop.run_until_complete(session.close())
        except RuntimeError:
            # If we're in an environment where the loop is running and not patched,
            # fall back to scheduling the close.
            try:
                self._pending_close_task = loop.create_task(session.close())
                self._pending_close_task.add_done_callback(lambda _: setattr(self, '_pending_close_task', None))
            except Exception as e:
                logger.info(f"Unable to schedule aiohttp session close: {e}")
        finally:
            self._aiohttp_session = None
            self._aiohttp_connector = None

    def close(self) -> None:
        """Close the HTTP client and release resources.

        Should be called when the API instance is no longer needed.
        Only closes the client if it was created by this instance.
        """
        # Close shared aiohttp session regardless of httpx client ownership.
        self._close_aiohttp_session()
        if self._owns_client and self.client is not None:
            self.client.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures client is closed."""
        self.close()

    def __del__(self):
        """Destructor - ensures client is closed when instance is garbage collected."""
        try:
            self.close()
        except Exception:
            pass  # Ignore errors during cleanup

    def _build_stream_timeout(self, read_timeout: float | None = None) -> httpx.Timeout:
        """Build an ``httpx.Timeout`` for streaming requests.

        Preserves connect/write/pool timeouts from the client while overriding
        the read timeout (default ``None`` disables the idle read timeout).
        """
        base = self.client.timeout
        if isinstance(base, httpx.Timeout):
            return httpx.Timeout(
                connect=base.connect,
                read=read_timeout,
                write=base.write,
                pool=base.pool,
            )
        return httpx.Timeout(base, read=read_timeout)

    @contextlib.contextmanager
    def _stream_request(self, method: str, endpoint: str, **kwargs):
        """Make streaming HTTP request with error handling.

        The response status is validated before control is handed to the
        caller, so error bodies are never written to disk as downloaded files
        and failed SSE streams do not look like completed empty streams.

        Args:
            method: HTTP method (GET, POST, PUT, DELETE)
            endpoint: API endpoint path
            **kwargs: Additional arguments for the request

        Yields:
            HTTP response object configured for streaming

        Raises:
            httpx.HTTPError: If the request fails

        Example:
            with api._stream_request('GET', '/large-file') as response:
                for chunk in response.iter_bytes():
                    process_chunk(chunk)
        """
        from datamint.exceptions import OfflineInferenceError
        from datamint.mlflow.flavors.offline_guard import (
            find_caller_location,
            is_offline_guard_active,
        )

        if is_offline_guard_active():
            raise OfflineInferenceError(
                violation_type="Datamint API Blocked",
                attempted=f"BaseApi {method.upper()} {endpoint}",
                hint=(
                    "Inference pods have no network access and cannot make Datamint API requests. "
                    "Do not call API endpoints or Resource server methods inside inference models."
                ),
                caller=find_caller_location(),
            )

        self._ensure_client_fresh()
        url = endpoint.lstrip('/')  # Remove leading slash for httpx

        try:
            with self.client.stream(method, url, **kwargs) as response:
                self._check_errors_response_httpx(response, url=url)
                yield response
        except httpx.RequestError as e:
            logger.error(f"Request error for streaming {method} {endpoint}: {e}")
            raise

    def _ensure_client_fresh(self) -> None:
        """Recreate the HTTP client if the process has been forked.

        PyTorch DataLoader forks worker processes that inherit the parent's
        httpx.Client with its open connection pool. Those inherited connections
        are in a corrupt state (the server sees the TCP socket closed/reused
        and replies with chunked data the worker misinterprets as an HTTP
        status line). Detecting a PID change and recreating the client
        avoids this issue.
        """
        current_pid = os.getpid()
        if current_pid != self._pid:
            logger.debug(
                f"PID changed from {self._pid} to {current_pid} (DataLoader fork detected). "
                "Recreating httpx client."
            )
            # Close the inherited client without going through our normal
            # close() path (which would also close the aiohttp session).
            try:
                self.client.close()
            except Exception:
                pass
            self.client = BaseApi._create_client(self.config)
            self._owns_client = True
            self._pid = current_pid
            # Invalidate any inherited aiohttp session as well.
            self._aiohttp_session = None
            self._aiohttp_connector = None
            self._pending_close_task = None

    def _make_request(self, method: str, endpoint: str, **kwargs) -> httpx.Response:
        """Make HTTP request with error handling and retries.

        Args:
            method: HTTP method (GET, POST, PUT, DELETE)
            endpoint: API endpoint path (example: '/projects')
            **kwargs: Additional arguments for the request

        Returns:
            HTTP response object

        Raises:
            httpx.HTTPStatusError: If the request fails
        """
        from datamint.exceptions import OfflineInferenceError
        from datamint.mlflow.flavors.offline_guard import (
            find_caller_location,
            is_offline_guard_active,
        )

        if is_offline_guard_active():
            raise OfflineInferenceError(
                violation_type="Datamint API Blocked",
                attempted=f"BaseApi {method.upper()} {endpoint}",
                hint=(
                    "Inference pods have no network access and cannot make Datamint API requests. "
                    "Do not call API endpoints or Resource server methods inside inference models."
                ),
                caller=find_caller_location(),
            )

        self._ensure_client_fresh()
        url = endpoint.lstrip('/')  # Remove leading slash for httpx

        if logger.isEnabledFor(logging.DEBUG):
            curl_command = self._generate_curl_command({"method": method,
                                                        "url": url,
                                                        "headers": self.client.headers,
                                                        **kwargs}, fail_silently=True)
            logger.debug('Equivalent curl command: "%s"', curl_command)
        response = self.client.request(method, url, **kwargs)
        self._check_errors_response_httpx(response, url=url)
        return response

    def _generate_curl_command(self,
                               request_args: dict,
                               fail_silently: bool = False) -> str:
        """
        Generate a curl command for debugging purposes.

        Args:
            request_args (dict): Request arguments dictionary containing method, url, headers, etc.

        Returns:
            str: Equivalent curl command
        """
        try:
            method = request_args.get('method', 'GET').upper()
            url = request_args['url']
            headers = request_args.get('headers', {})
            data = request_args.get('json') or request_args.get('data')
            params = request_args.get('params')

            curl_command = ['curl']

            # Add method if not GET
            if method != 'GET':
                curl_command.extend(['-X', method])

            # Add headers
            for key, value in headers.items():
                if key.lower() == 'apikey':
                    value = '<YOUR-API-KEY>'  # Mask API key for security
                elif key.lower() == 'authorization':
                    value = 'Bearer <YOUR-API-KEY>'  # Mask API key for security
                curl_command.extend(['-H', f"'{key}: {value}'"])

            # Add query parameters
            if params:
                param_str = '&'.join([f"{k}={v}" for k, v in params.items()])
                url = f"{url}?{param_str}"
            # Add URL
            curl_command.append(f"'{url}'")

            # Add data
            if data:
                if isinstance(data, aiohttp.FormData):  # Check if it's aiohttp.FormData
                    # Handle FormData by extracting fields
                    form_parts = []
                    for options, headers, value in data._fields:
                        # get the name from options
                        name = options.get('name', 'file')
                        if hasattr(value, 'read'):  # File-like object
                            filename = getattr(value, 'name', 'file')
                            form_parts.extend(['-F', f"'{name}=@{filename}'"])
                        else:
                            form_parts.extend(['-F', f"'{name}={value}'"])
                    curl_command.extend(form_parts)
                elif isinstance(data, dict):
                    curl_command.extend(['-d', f"'{json.dumps(data)}'"])
                else:
                    curl_command.extend(['-d', f"'{data}'"])

            return ' '.join(curl_command)
        except Exception as e:
            if fail_silently:
                logger.debug(f"Error generating curl command: {e}")
                return "<error generating curl command>"
            raise

    @staticmethod
    def get_status_code(e: httpx.HTTPError | aiohttp.ClientError) -> int:
        if hasattr(e, 'response') and e.response is not None:
            # httpx.HTTPStatusError
            return e.response.status_code
        if hasattr(e, 'status'):
            # aiohttp.ClientResponseError
            return e.status
        if hasattr(e, 'status_code'):
            return e.status_code
        logger.debug(f"Unable to get status code from exception of type {type(e)}")
        return -1

    @staticmethod
    def _has_status_code(e: httpx.HTTPError | aiohttp.ClientResponseError,
                         status_code: int) -> bool:
        return BaseApi.get_status_code(e) == status_code

    def _check_errors_response_httpx(self,
                                     response: httpx.Response,
                                     url: str):
        response_json = None
        try:
            response.raise_for_status()
        except httpx.ConnectError as e:
            if "CERTIFICATE_VERIFY_FAILED" in str(e) or "certificate verify failed" in str(e).lower():
                self._raise_ssl_error(e)
            raise NetworkError(str(e)) from e
        except httpx.HTTPError as e:
            raw_text = ''
            response_json = None
            try:
                # Streaming responses have not been consumed yet; accessing
                # ``.text``/``.json()`` directly raises ``ResponseNotRead``.
                # Error bodies are small, so read them to keep the message.
                response.read()
                raw_text = response.text
            except Exception:
                pass
            try:
                if raw_text:
                    response_json = json.loads(raw_text)
            except Exception:
                pass

            error_msg = f"{getattr(e, 'message', str(e))} | {raw_text}"
            if response_json:
                error_msg = f"{error_msg} | {response_json}"

            status_code = response.status_code
            if status_code == 401:
                raise AuthenticationError(error_msg) from e
            if status_code == 403:
                raise PermissionDeniedError(error_msg) from e
            if status_code in (400, 422):
                raise ValidationError(error_msg) from e
            if status_code == 404:
                new_error_msg = error_msg.replace('404 Not Found', '')
                if ' not found' in new_error_msg.lower() or 'Not Found' in new_error_msg:
                    raise ItemNotFoundError('unknown', {})
                raise ValidationError(error_msg) from e
            if status_code >= 500:
                raise ServerError(error_msg, status_code=status_code) from e
            raise
        return response_json

    async def _check_errors_response_aiohttp(self,
                                             response: aiohttp.ClientResponse,
                                             url: str):
        response_json = None
        try:
            if not response.ok:
                raw_text = None
                try:
                    raw_text = await response.text()
                except Exception as e2:
                    logger.debug("Failed to read error response body: %s", e2)
                try:
                    if raw_text:
                        response_json = json.loads(raw_text)
                    else:
                        response_json = await response.json()
                except Exception as e2:
                    logger.debug("Failed to parse JSON from error response: %s", e2)
                response.raise_for_status()
        except aiohttp.ClientConnectionError as e:
            raise NetworkError(str(e)) from e
        except aiohttp.ClientResponseError as e:
            error_msg = str(getattr(e, 'message', e))
            status_code = BaseApi.get_status_code(e)
            # Only read the body on error to get detailed message; do NOT read on success
            # as that would exhaust the stream before callers can iterate over it.

            if response_json:
                error_msg = f"{error_msg} | {response_json}"
            elif raw_text:
                error_msg = f"{error_msg} | {raw_text}"
            logger.error(f"HTTP error {status_code} for {url}: {error_msg}")
            if status_code == 401:
                raise AuthenticationError(error_msg) from e
            if status_code == 403:
                raise PermissionDeniedError(error_msg) from e
            if status_code in (400, 422):
                raise ValidationError(error_msg) from e
            if status_code == 404:
                if ' not found' in error_msg.lower() or 'Not Found' in error_msg:
                    raise ItemNotFoundError('unknown', {})
                raise ValidationError(error_msg) from e
            if status_code >= 500:
                raise ServerError(error_msg, status_code=status_code) from e
            raise
        return response_json

    @staticmethod
    def _parse_retry_after(headers: Any) -> float | None:
        if not headers:
            return None
        raw = headers.get('Retry-After')
        if raw is None:
            return None
        try:
            return max(0.0, min(float(raw), _MAX_RETRY_AFTER_SECONDS))
        except (TypeError, ValueError):
            return None

    @contextlib.asynccontextmanager
    async def _make_request_async(self,
                                  method: str,
                                  endpoint: str,
                                  session: aiohttp.ClientSession | None = None,
                                  *,
                                  data_factory: Callable[[], Any] | None = None,
                                  use_semaphore: bool = True,
                                  **kwargs) -> AsyncGenerator[aiohttp.ClientResponse, None]:
        """Make asynchronous HTTP request with error handling as an async context manager.

        Args:
            method: HTTP method (GET, POST, PUT, DELETE)
            endpoint: API endpoint path
            session: Optional aiohttp session. If None, a new one will be created.
            data_factory: Optional zero-arg callable that builds a fresh request body
                (e.g. an ``aiohttp.FormData`` with rewound file streams) on each attempt,
                enabling safe retries on dropped keep-alive connections and transient 429/5xx.
            use_semaphore: Whether to guard the request with ``self.semaphore``. Callers
                that already bound concurrency via ``_run_bounded`` may pass ``False`` so
                higher caller-requested concurrency is not silently capped at 20.
            **kwargs: Additional arguments for the request

        Yields:
            An aiohttp.ClientResponse object.

        Raises:
            aiohttp.ClientError: If the request fails

        Example:
            .. code-block:: python

                async with api._make_request_async('GET', '/data') as response:
                    data = await response.json()
        """
        from datamint.exceptions import OfflineInferenceError
        from datamint.mlflow.flavors.offline_guard import (
            find_caller_location,
            is_offline_guard_active,
        )

        if is_offline_guard_active():
            raise OfflineInferenceError(
                violation_type="Datamint API Blocked",
                attempted=f"BaseApi async {method.upper()} {endpoint}",
                hint=(
                    "Inference pods have no network access and cannot make Datamint API requests. "
                    "Do not call API endpoints or Resource server methods inside inference models."
                ),
                caller=find_caller_location(),
            )

        self._ensure_client_fresh()

        if data_factory is not None and 'data' in kwargs:
            raise ValueError("Pass either 'data' or 'data_factory', not both.")

        if session is None:
            session = self._get_aiohttp_session()

            async with self._make_request_async(
                method,
                endpoint,
                session,
                data_factory=data_factory,
                use_semaphore=use_semaphore,
                **kwargs,
            ) as resp:
                yield resp
            return

        url = f"{_base_url_with_port(self.config)}/{endpoint.lstrip('/')}"

        headers = kwargs.pop('headers', {})
        if self.config.api_key:
            headers['apikey'] = self.config.api_key

        if 'timeout' in kwargs:
            timeout = kwargs.pop('timeout')
            # Ensure timeout is a ClientTimeout object
            if isinstance(timeout, (int, float)):
                timeout = aiohttp.ClientTimeout(total=timeout)
        else:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout)

        response = None
        if logger.isEnabledFor(logging.DEBUG):
            curl_cmd = self._generate_curl_command(
                {"method": method, "url": url, "headers": headers, **kwargs},
                fail_silently=True
            )
            logger.debug(f'Equivalent curl command: "{curl_cmd}"')
        body_data = kwargs.get('data')
        retryable = data_factory is not None or body_data is None or isinstance(body_data, (dict, str, bytes))
        max_retries = max(0, int(self.config.max_retries))
        max_attempts = (max_retries + 1) if retryable else 1
        sem_ctx = self.semaphore if use_semaphore else contextlib.nullcontext()
        async with sem_ctx:
            try:
                for attempt in range(max_attempts):
                    request_kwargs = {**kwargs, 'data': data_factory()} if data_factory is not None else kwargs
                    try:
                        response = await session.request(
                            method=method,
                            url=url,
                            headers=dict(headers),
                            timeout=timeout,
                            **request_kwargs,
                        )
                    except aiohttp.ServerDisconnectedError:
                        if retryable and attempt + 1 < max_attempts:
                            logger.debug(
                                "Pooled connection closed by server for %s %s (attempt %d/%d); retrying.",
                                method,
                                url,
                                attempt + 1,
                                max_attempts,
                            )
                            continue
                        raise
                    except aiohttp.ClientOSError as e:
                        if retryable and attempt < max_retries:
                            delay = 0.5 * (2 ** attempt) + random.uniform(0.0, 0.25)
                            logger.debug(
                                "Transient connection error for %s %s (%s); retrying in %.2fs.",
                                method,
                                url,
                                e,
                                delay,
                            )
                            await asyncio.sleep(delay)
                            continue
                        raise

                    if retryable and response.status in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                        retry_after = self._parse_retry_after(getattr(response, 'headers', None))
                        delay = (
                            retry_after
                            if retry_after is not None
                            else 0.5 * (2 ** attempt) + random.uniform(0.0, 0.25)
                        )
                        logger.debug(
                            "Transient HTTP %d for %s %s; retrying in %.2fs (attempt %d/%d).",
                            response.status,
                            method,
                            url,
                            delay,
                            attempt + 1,
                            max_retries + 1,
                        )
                        response.release()
                        response = None
                        await asyncio.sleep(delay)
                        continue
                    break
                await self._check_errors_response_aiohttp(response, url=url)
                yield response
            except aiohttp.ClientConnectorCertificateError as e:
                self._raise_ssl_error(e)
            except aiohttp.ClientError as e:
                # Check for SSL errors in other client errors
                if "certificate" in str(e).lower() or "ssl" in str(e).lower():
                    self._raise_ssl_error(e)
                raise
            finally:
                # the async context manager will automatically run this after exiting the with-block.
                if response is not None:
                    response.release()

    async def _make_request_async_json(self,
                                       method: str,
                                       endpoint: str,
                                       session: aiohttp.ClientSession | None = None,
                                       *,
                                       data_factory: Callable[[], Any] | None = None,
                                       use_semaphore: bool = True,
                                       **kwargs):
        """Make asynchronous HTTP request and parse JSON response.

        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint path
            session: Optional aiohttp session. If None, a new one will be created.
            data_factory: Optional zero-arg callable producing a fresh body per retry attempt.
            use_semaphore: Whether to guard the request with ``self.semaphore``.
            **kwargs: Additional arguments for the request

        Returns:
            Parsed JSON response or error information.
        """
        async with self._make_request_async(
            method,
            endpoint,
            session=session,
            data_factory=data_factory,
            use_semaphore=use_semaphore,
            **kwargs,
        ) as resp:
            return await resp.json()

    def _make_request_with_pagination(self,
                                      method: str,
                                      endpoint: str,
                                      return_field: str | None = None,
                                      limit: int | None = None,
                                      max_page_size: int | None = None,
                                      **kwargs
                                      ) -> Generator[tuple[httpx.Response, list | dict | str], None, None]:
        """Make paginated HTTP requests, yielding each page of results.

        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint path
            return_field: Optional field name to extract from each item in the response
            limit: Optional maximum number of items to retrieve
            max_page_size: Optional cap on the per-request page size, for endpoints
                whose server route enforces a lower limit than the client default.
            **kwargs: Additional arguments for the request (e.g., params, json)

        Yields:
            Tuples of (HTTP response, items from the current page `response.json()`, for convenience)
        """
        offset = 0
        total_fetched = 0
        page_size = min(_PAGE_LIMIT, max_page_size) if max_page_size is not None else _PAGE_LIMIT

        use_json_pagination = method.upper() == 'POST' and 'json' in kwargs and isinstance(kwargs['json'], dict)

        if not use_json_pagination:
            params = dict(kwargs.get('params', {}))
            # Ensure kwargs carries our params reference so mutations below take effect
            kwargs['params'] = params

        while True:
            if limit is not None and total_fetched >= limit:
                break

            page_limit = page_size
            if limit is not None:
                remaining = limit - total_fetched
                page_limit = min(page_size, remaining)

            if use_json_pagination:
                kwargs['json']['offset'] = str(offset)
                kwargs['json']['limit'] = str(page_limit)
            else:
                params['offset'] = offset
                params['limit'] = page_limit

            response = self._make_request(method=method,
                                          endpoint=endpoint,
                                          **kwargs)
            items = self._convert_array_response(response.json(), return_field=return_field)

            if not items:
                break

            items_to_yield = items
            if limit is not None:
                # This ensures we don't yield more than the limit if the API returns more than requested in the last page
                items_to_yield = items[:limit - total_fetched]

            yield response, items_to_yield
            total_fetched += len(items_to_yield)

            if len(items) < page_size:
                break

            offset += len(items)

    def _convert_array_response(self,
                                data: dict | list,
                                return_field: str | None = None) -> list | dict | str:
        """Normalize array-like responses into a list when possible.

        Args:
            data: Parsed JSON response.
            return_field: Preferred top-level field to extract when present.

        Returns:
            A list of items when identifiable, otherwise the original data.
        """
        if isinstance(data, list):
            items = data
        else:
            if 'data' in data:
                items = data['data']
            elif 'items' in data:
                items = data['items']
            else:
                return data
            if return_field is not None:
                if 'totalCount' in data and len(items) == 1 and return_field in items[0]:
                    items = items[0][return_field]
        return items

    @staticmethod
    def _open_video_container(bytes_array: bytes) -> 'av.container.InputContainer':
        """Open a video from raw bytes

        The caller owns the returned container: use it (e.g. container.decode(video=0)
        to iterate frames) and close it when done (container.close() or a with block).

        Returns:
            Opened InputContainer.
        """
        import av

        try:
            return av.open(BytesIO(bytes_array), mode='r')
        except av.FFmpegError as e:
            raise ValueError(f"Could not open video content: {e}") from e

    @staticmethod
    def convert_format(bytes_array: bytes,
                       mimetype: str | None = None,
                       file_path: str | None = None
                       ) -> 'ImagingData | av.container.InputContainer | bytes':
        """ Convert the bytes array to the appropriate format based on the mimetype.

        Args:
            bytes_array: Raw file content bytes
            mimetype: Optional MIME type of the content
            file_path: Path to the source file. Required when mimetype is a NIfTI type
                (used to load the file with ``nibabel``).

        Returns:
            Converted content in appropriate format (pydicom.Dataset, PIL Image,
            av.container.InputContainer``)

        Example:
            >>> fpath = 'path/to/file.dcm'
            >>> with open(fpath, 'rb') as f:
            ...     dicom_bytes = f.read()
            >>> dicom = BaseApi.convert_format(dicom_bytes)

        """
        import nibabel as nib
        import pydicom
        from medimgkit.format_detection import GZIP_MIME_TYPES

        if mimetype is None:
            mimetype, _ext = BaseApi._determine_mimetype(bytes_array)
            if mimetype is None:
                raise ValueError("Could not determine mimetype from content.")
        content_io = BytesIO(bytes_array)
        if mimetype.endswith('/dicom') or mimetype == 'application/x-dicom':
            return pydicom.dcmread(content_io)
        elif mimetype.endswith('nifti'):
            try:
                ndata = nib.Nifti1Image.from_stream(content_io)
                ndata.get_fdata()  # force loading before IO is closed
                return ndata
            except Exception:
                if file_path is not None:
                    ndata = nib.load(file_path)
                    ndata.get_fdata()  # force loading before IO is closed
                    return ndata
                raise
        elif mimetype.startswith('image/'):
            return Image.open(content_io)
        elif mimetype.startswith('video/'):
            return BaseApi._open_video_container(bytes_array)
        elif mimetype == 'application/json':
            return json.loads(bytes_array)
        elif mimetype == 'application/octet-stream':
            return bytes_array
        elif mimetype in GZIP_MIME_TYPES:
            # let's hope it's a .nii.gz
            with gzip.open(content_io, 'rb') as f:
                ndata = nib.Nifti1Image.from_stream(f)
                ndata.get_fdata()  # force loading before IO is closed
                return ndata
        elif mimetype == 'application/x-empty':
            raise ValueError("Empty file content.")

        raise ValueError(f"Unsupported mimetype: {mimetype}")

    @staticmethod
    def _determine_mimetype(content: bytes,
                            declared_mimetype: str | None = None) -> tuple[str | None, str | None]:
        """Infer MIME type and file extension from content and optional declared type.

        Args:
            content: Raw file content bytes
            declared_mimetype: Optional MIME type declared by the source, used as a fallback if content-based detection fails

        Returns:
            Tuple of (inferred_mimetype, file_extension)
        """
        from medimgkit.format_detection import (
            DEFAULT_MIME_TYPE,
            guess_extension,
            guess_typez,
        )
        # Determine mimetype from file content
        mimetype_list, ext = guess_typez(content, use_magic=True)
        mimetype = mimetype_list[-1]

        # get mimetype from resource info if not detected
        if declared_mimetype is not None:
            if mimetype is None or mimetype == DEFAULT_MIME_TYPE:
                mimetype = declared_mimetype
                ext = guess_extension(mimetype)

        return mimetype, ext

    @staticmethod
    async def _run_bounded(
        items: Sequence[Any],
        worker_fn: Callable[[int, Any], Awaitable[Any]],
        concurrency: int = _ASYNC_REQUEST_LIMIT,
        on_error: Literal['raise', 'skip'] = 'raise',
        on_item_complete: Callable[[int, Any], None] | None = None,
    ) -> list[Any]:
        """Run ``worker_fn(idx, item)`` across ``items`` using a bounded worker pool.

        Unlike chunked ``asyncio.gather`` batches, a worker pool avoids straggler
        barriers between batches while capping concurrent in-flight tasks.
        """
        n_items = len(items)
        if n_items == 0:
            return []

        results: list[Any] = [None] * n_items
        queue: asyncio.Queue[tuple[int, Any]] = asyncio.Queue()
        for idx, item in enumerate(items):
            queue.put_nowait((idx, item))

        async def _worker() -> None:
            while True:
                try:
                    idx, item = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    res = await worker_fn(idx, item)
                    results[idx] = res
                except Exception as exc:
                    if on_error == 'skip':
                        results[idx] = exc
                        res = exc
                    else:
                        raise
                finally:
                    queue.task_done()
                if on_item_complete is not None:
                    on_item_complete(idx, res)

        n_workers = max(1, min(concurrency, n_items))
        workers = [asyncio.create_task(_worker()) for _ in range(n_workers)]
        try:
            await asyncio.gather(*workers)
        except Exception:
            for w in workers:
                if not w.done():
                    w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            raise
        return results

    @staticmethod
    async def _run_bounded_iter(
        items: Iterable[Any],
        worker_fn: Callable[[int, Any], Awaitable[Any]],
        concurrency: int = _ASYNC_REQUEST_LIMIT,
        on_error: Literal['raise', 'skip'] = 'raise',
        on_item_complete: Callable[[int, Any], None] | None = None,
    ) -> list[Any]:
        """Lazily pull from ``items`` and run ``worker_fn(idx, item)`` with bounded concurrency.

        Unlike :meth:`_run_bounded`, this does not materialize ``items`` upfront so callers
        can stream generators with O(concurrency) memory usage.
        """
        if isinstance(items, Sequence):
            return await BaseApi._run_bounded(
                items,
                worker_fn,
                concurrency=concurrency,
                on_error=on_error,
                on_item_complete=on_item_complete,
            )

        it = iter(items)
        results_by_idx: dict[int, Any] = {}
        next_idx = 0
        exhausted = False

        async def _worker() -> None:
            nonlocal next_idx, exhausted
            while True:
                if exhausted:
                    return
                try:
                    item = next(it)
                except StopIteration:
                    exhausted = True
                    return
                idx = next_idx
                next_idx += 1
                try:
                    res = await worker_fn(idx, item)
                    results_by_idx[idx] = res
                except Exception as exc:
                    if on_error == 'skip':
                        results_by_idx[idx] = exc
                        res = exc
                    else:
                        raise
                if on_item_complete is not None:
                    on_item_complete(idx, res)

        n_workers = max(1, concurrency)
        workers = [asyncio.create_task(_worker()) for _ in range(n_workers)]
        try:
            await asyncio.gather(*workers)
        except Exception:
            for w in workers:
                if not w.done():
                    w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            raise
        return [results_by_idx[i] for i in range(next_idx)]
