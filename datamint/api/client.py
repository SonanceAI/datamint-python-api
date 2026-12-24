import logging
from typing import Any, ClassVar

import datamint.configs
from datamint.exceptions import AuthenticationError, NetworkError
from datamint.utils.urls import derive_mlflow_url

from .base_api import ApiConfig, BaseApi
from .endpoints import (
    AnnotationsApi,
    AnnotationWorklistApi,
    DatasetsInfoApi,
    DeployModelApi,
    InferenceApi,
    PodLogsApi,
    ProjectsApi,
    ResourcesApi,
    UsersApi,
    ValidationStudiesApi,
)
from .endpoints.models_api import ModelsApi

_LOGGER = logging.getLogger(__name__)

class Api:
    """Main API client that provides access to all endpoint handlers."""
    DEFAULT_SERVER_URL = 'https://api.datamint.io'
    DATAMINT_API_VENV_NAME = datamint.configs.ENV_VARS[datamint.configs.APIKEY_KEY]

    _API_MAP: ClassVar[dict[str, type[BaseApi]]] = {
        'projects': ProjectsApi,
        'resources': ResourcesApi,
        'annotations': AnnotationsApi,
        'users': UsersApi,
        'datasets': DatasetsInfoApi,
        'models': ModelsApi,
        'annotationworklists': AnnotationWorklistApi,
        'deploy': DeployModelApi,
        'inference': InferenceApi,
        'pod_logs': PodLogsApi,
        'validation_studies': ValidationStudiesApi,
    }

    # (server_url, api_key, verify_ssl) signatures already verified successfully in
    # this process. Lets check_connection=True skip a redundant network round-trip
    # (e.g. one per DataLoader worker or dataset auto-refresh) once a given
    # configuration is known to work. A changed value simply misses the cache,
    # forcing a fresh check.
    _verified_connections: ClassVar[set[tuple[str, str | None, bool | str]]] = set()

    def __init__(self,
                 server_url: str | None = None,
                 api_key: str | None = None,
                 timeout: float = 30.0, max_retries: int = 2,
                 check_connection: bool = True,
                 verify_ssl: bool | str = True) -> None:
        """Initialize the API client.

        Args:
            server_url: Base URL for the API
            api_key: Optional API key for authentication
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            check_connection: Whether to check connection on initialization. Skipped
                automatically if this exact (server_url, api_key, verify_ssl) combination
                already passed a check earlier in this process.
            verify_ssl: Whether to verify SSL certificates. Default is True.
                Set to False only in development environments with self-signed certificates.
                Can also be a path to a CA bundle file for custom certificate verification.
        """
        from datamint.exceptions import OfflineInferenceError
        from datamint.mlflow.flavors.offline_guard import (
            find_caller_location,
            is_offline_guard_active,
        )

        if is_offline_guard_active():
            raise OfflineInferenceError(
                violation_type="Datamint API Blocked",
                attempted="datamint.Api()",
                hint=(
                    "Inference pods have no network access and cannot connect to the Datamint API. "
                    "Pass all required data via LocalResource inputs or bundled model artifacts."
                ),
                caller=find_caller_location(),
            )

        if server_url is None:
            server_url = datamint.configs.get_value(datamint.configs.APIURL_KEY)
            if server_url is None:
                server_url = Api.DEFAULT_SERVER_URL
        server_url = server_url.rstrip('/')
        if api_key is None:
            api_key = datamint.configs.get_value(datamint.configs.APIKEY_KEY)
            if api_key is None:
                msg = "API key not provided! Use the environment variable " + \
                    f"{Api.DATAMINT_API_VENV_NAME} or pass it as an argument."
                raise AuthenticationError(msg)
        self.config = ApiConfig(
            server_url=server_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
            verify_ssl=verify_ssl
        )
        self.high_config = ApiConfig(
            server_url=server_url,
            api_key=api_key,
            timeout=900,
            max_retries=max_retries,
            verify_ssl=verify_ssl,
        )
        # The MLflow server lives on a dedicated host in production and on the
        # same host as the API in local/dev. `derive_mlflow_url` returns the full
        # URL including the port, so `port` is intentionally left as None to avoid
        # double-appending it in `BaseApi._create_client`.
        mlflow_server_url = derive_mlflow_url(server_url)
        if mlflow_server_url is None:
            _LOGGER.warning(
                "Could not derive MLflow server URL from '%s'; falling back to the API URL",
                server_url,
            )
            mlflow_server_url = server_url
        else:
            _LOGGER.debug("Derived MLflow server URL '%s' from API URL '%s'", mlflow_server_url, server_url)
        self.mlflow_config = ApiConfig(
            server_url=mlflow_server_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
            port=None,
            verify_ssl=verify_ssl
        )
        self._client = None
        self._highclient = None
        self._mlclient = None
        self._endpoints: dict[str, BaseApi] = {}
        self._connection_signature = (server_url, api_key, verify_ssl)
        if check_connection and self._connection_signature not in Api._verified_connections:
            self.check_connection()

    def check_connection(self):
        try:
            self.projects.get_list(limit=1)
        except Exception as e:
            raise NetworkError("Error connecting to the Datamint API."
                               " Please check your api_key and/or other configurations.") from e
        Api._verified_connections.add(self._connection_signature)

    def close(self) -> None:
        """Close underlying HTTP clients and any shared aiohttp sessions.

        Recommended for notebooks / long-running processes.
        """
        # Close per-endpoint resources (aiohttp sessions, etc.)
        for endpoint in list(self._endpoints.values()):
            try:
                endpoint.close()
            except Exception as e:
                _LOGGER.warning(f"Error closing endpoint {endpoint}: {e}")

        # Close shared httpx clients owned by this Api
        for client in (self._client, self._highclient, self._mlclient):
            try:
                if client is not None:
                    client.close()
            except Exception as e:
                _LOGGER.info(f"Error closing client {client}: {e}")

    def _get_endpoint(self, name: str, is_mlflow: bool = False):
        if is_mlflow:
            if self._mlclient is None:
                self._mlclient = BaseApi._create_client(self.mlflow_config)
            client = self._mlclient
            endpoint_config = self.mlflow_config
        elif name in ['resources', 'annotations']:
            if self._highclient is None:
                self._highclient = BaseApi._create_client(self.high_config)
            client = self._highclient
            endpoint_config = self.high_config
        else:
            if self._client is None:
                self._client = BaseApi._create_client(self.config)
            client = self._client
            endpoint_config = self.config
        if name not in self._endpoints:
            api_class = self._API_MAP[name]
            # Inject ProjectsApi into InferenceApi for project_name → project_id resolution
            kwargs: dict[str, Any] = {}
            if name == 'inference':
                kwargs['projects_api'] = self.projects
            elif name == 'models':
                kwargs['deploy_api'] = self.deploy
                kwargs['projects_api'] = self.projects
            elif name == 'validation_studies':
                kwargs['models_api'] = self.models
                kwargs['projects_api'] = self.projects
            # Build the endpoint with the same config used for its HTTP client so that
            # aiohttp-based uploads (resource/segmentation/annotation files) fall back to
            # the intended timeout instead of the default 30s. The `resources` and
            # `annotations` endpoints intentionally use `high_config` (900s).
            endpoint = api_class(endpoint_config, client=client, **kwargs)
            # Inject this API instance into the endpoint so it can inject into entities
            endpoint._api_instance = self
            self._endpoints[name] = endpoint
        return self._endpoints[name]

    @property
    def projects(self) -> ProjectsApi:
        return self._get_endpoint('projects')

    @property
    def resources(self) -> ResourcesApi:
        return self._get_endpoint('resources')

    @property
    def annotations(self) -> AnnotationsApi:
        return self._get_endpoint('annotations')

    @property
    def users(self) -> UsersApi:
        return self._get_endpoint('users')

    @property
    def _datasetsinfo(self) -> DatasetsInfoApi:
        """Internal property to access DatasetsInfoApi."""
        return self._get_endpoint('datasets')

    @property
    def models(self) -> ModelsApi:
        """Access the model registry endpoints (mlflow-adjacent host)."""
        return self._get_endpoint('models', is_mlflow=True)

    @property
    def annotationworklists(self) -> AnnotationWorklistApi:
        return self._get_endpoint('annotationworklists')

    @property
    def annotationsets(self) -> AnnotationWorklistApi:
        """Alias for annotationworklists endpoint."""
        return self.annotationworklists

    @property
    def worklist(self) -> AnnotationWorklistApi:
        """Alias for annotationworklists endpoint."""
        return self.annotationworklists

    @property
    def deploy(self) -> DeployModelApi:
        """Access deployment management endpoints."""
        return self._get_endpoint('deploy', is_mlflow=True)

    @property
    def inference(self) -> InferenceApi:
        """Access model inference endpoints."""
        return self._get_endpoint('inference', is_mlflow=True)

    @property
    def pod_logs(self) -> PodLogsApi:
        """Access serving-pod log endpoints."""
        return self._get_endpoint('pod_logs', is_mlflow=True)

    @property
    def validation_studies(self) -> ValidationStudiesApi:
        """Access validation study endpoints."""
        return self._get_endpoint('validation_studies')

    def __getstate__(self) -> dict:
        return {
            'server_url': self.config.server_url,
            'api_key': self.config.api_key,
            'timeout': self.config.timeout,
            'max_retries': self.config.max_retries,
            'verify_ssl': self.config.verify_ssl,
        }

    def __setstate__(self, state: dict) -> None:
        self.__init__(check_connection=False, **state)
