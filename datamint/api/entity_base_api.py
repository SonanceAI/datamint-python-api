import asyncio
import contextlib
import logging
import re
from collections.abc import AsyncGenerator, Sequence
from typing import Any, Generic, Literal, TypeVar, overload

import aiohttp
import httpx

from datamint.entities.base_entity import BaseEntity
from datamint.exceptions import ItemNotFoundError, ServerError, ValidationError

from .base_api import ApiConfig, BaseApi

_UUID_PATTERN = re.compile(
    r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
    re.IGNORECASE
)

logger = logging.getLogger(__name__)
T = TypeVar('T', bound=BaseEntity)


class EntityBaseApi(BaseApi, Generic[T]):
    """Base API handler for entity-related endpoints with CRUD operations.

    This class provides a template for API handlers that work with specific
    entity types, offering common CRUD operations with proper typing.

    Type Parameters:
        T: The entity type this API handler manages (must extend BaseEntity)
    """

    def __init__(self, config: ApiConfig,
                 entity_class: type[T],
                 endpoint_base: str,
                 client: httpx.Client | None = None
                 ) -> None:
        """Initialize the entity API handler.

        Args:
            config: API configuration containing base URL, API key, etc.
            entity_class: The entity class this handler manages
            endpoint_base: Base endpoint path (e.g., 'projects', 'annotations')
            client: Optional HTTP client instance. If None, a new one will be created.
        """
        super().__init__(config, client)
        self.__entity_class = entity_class
        self.endpoint_base = endpoint_base.strip('/')

    def _init_entity_obj(self, **kwargs) -> T:
        obj = self.__entity_class(**kwargs)
        obj._api = self
        return obj

    @staticmethod
    def _entid(entity: BaseEntity | str) -> str:
        return entity if isinstance(entity, str) else entity.id

    @overload
    @staticmethod
    def _resolve_entity_id_arg(
        entity: BaseEntity | str | None,
        entity_id: str | None,
        *,
        entity_name: str,
        id_name: str,
        required: Literal[True],
        method_name: str | None = None,
    ) -> str: ...

    @overload
    @staticmethod
    def _resolve_entity_id_arg(
        entity: BaseEntity | str | None,
        entity_id: str | None,
        *,
        entity_name: str,
        id_name: str,
        required: Literal[False] = False,
        method_name: str | None = None,
    ) -> str | None: ...

    @staticmethod
    def _resolve_entity_id_arg(
        entity: BaseEntity | str | None,
        entity_id: str | None,
        *,
        entity_name: str,
        id_name: str,
        required: bool = False,
        method_name: str | None = None,
    ) -> str | None:
        """Resolve a mutually exclusive ``(entity, entity_id)`` pair to an ID string."""
        if entity is not None and entity_id is not None:
            raise ValueError(f"Pass either '{entity_name}' or '{id_name}', not both.")
        value = entity if entity is not None else entity_id
        if value is None:
            if required:
                prefix = f"{method_name}() " if method_name else ""
                raise TypeError(f"{prefix}missing required argument: '{entity_name}' (or '{id_name}')")
            return None
        return EntityBaseApi._entid(value)

    @overload
    @staticmethod
    def _resolve_entity_ids_arg(
        entities: Sequence[BaseEntity | str] | None,
        entity_ids: Sequence[str] | None,
        *,
        entities_name: str,
        ids_name: str,
        required: Literal[True],
        method_name: str | None = None,
    ) -> list[str]: ...

    @overload
    @staticmethod
    def _resolve_entity_ids_arg(
        entities: Sequence[BaseEntity | str] | None,
        entity_ids: Sequence[str] | None,
        *,
        entities_name: str,
        ids_name: str,
        required: Literal[False] = False,
        method_name: str | None = None,
    ) -> list[str] | None: ...

    @staticmethod
    def _resolve_entity_ids_arg(
        entities: Sequence[BaseEntity | str] | None,
        entity_ids: Sequence[str] | None,
        *,
        entities_name: str,
        ids_name: str,
        required: bool = False,
        method_name: str | None = None,
    ) -> list[str] | None:
        """Resolve a mutually exclusive ``(entities, entity_ids)`` pair to a list of ID strings."""
        if entities is not None and entity_ids is not None:
            raise ValueError(f"Pass either '{entities_name}' or '{ids_name}', not both.")
        value = entities if entities is not None else entity_ids
        if value is None:
            if required:
                prefix = f"{method_name}() " if method_name else ""
                raise TypeError(f"{prefix}missing required argument: '{entities_name}' (or '{ids_name}')")
            return None
        if isinstance(value, (str, bytes, BaseEntity)):
            arg_name = entities_name if entities is not None else ids_name
            raise TypeError(f"'{arg_name}' must be a sequence of IDs or entities, not {type(value).__name__}.")
        return [EntityBaseApi._entid(item) for item in value]

    def _validate_entity_id(self, entity_id: str) -> None:
        self._validate_uuid(entity_id)

    def _build_entity_path(self, entity_id: str, add_path: str = '') -> str:
        normalized_add_path = '/'.join(add_path.strip().strip('/').split('/'))
        entity_path = f'/{self.endpoint_base}/{entity_id}'
        if not normalized_add_path:
            return entity_path
        return f'{entity_path}/{normalized_add_path}'

    def _make_entity_request(self,
                             method: str,
                             entity_id: str | BaseEntity,
                             add_path: str = '',
                             **kwargs) -> httpx.Response:
        """
        Make an HTTP request for a specific entity by its ID.
        It is basically a wrapper around :py:meth:`_make_request` that
        constructs the URL for the entity in this form: `/{endpoint_base}/{entity_id}/{add_path}`
        """
        try:
            entity_id = self._entid(entity_id)
            self._validate_entity_id(entity_id)
            return self._make_request(method, self._build_entity_path(entity_id, add_path), **kwargs)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise ItemNotFoundError(self.endpoint_base, {'id': entity_id}) from e
            raise
        except ItemNotFoundError as e:
            e.set_params(self.endpoint_base, {'id': entity_id})
            raise
        except ValidationError as e:
            if e.__cause__ is not None and BaseApi.get_status_code(e.__cause__) == 404:
                raise ItemNotFoundError(self.endpoint_base, {'id': entity_id}) from e
            raise

    @contextlib.asynccontextmanager
    async def _make_entity_request_async(self,
                                         method: str,
                                         entity_id: str | BaseEntity,
                                         add_path: str = '',
                                         session: aiohttp.ClientSession | None = None,
                                         **kwargs) -> AsyncGenerator[aiohttp.ClientResponse, None]:
        try:
            entity_id = self._entid(entity_id)
            self._validate_entity_id(entity_id)
            async with self._make_request_async(method,
                                                self._build_entity_path(entity_id, add_path),
                                                session=session,
                                                **kwargs) as resp:
                yield resp
        except aiohttp.ClientResponseError as e:
            if e.status == 404:
                raise ItemNotFoundError(self.endpoint_base, {'id': entity_id}) from e
            raise
        except ItemNotFoundError as e:
            e.set_params(self.endpoint_base, {'id': entity_id})
            raise
        except ValidationError as e:
            if e.__cause__ is not None and BaseApi.get_status_code(e.__cause__) == 404:
                raise ItemNotFoundError(self.endpoint_base, {'id': entity_id}) from e
            raise

    async def _make_entity_request_async_json(self,
                                              method: str,
                                              entity_id: str | BaseEntity,
                                              add_path: str = '',
                                              session: aiohttp.ClientSession | None = None,
                                              **kwargs):
        async with self._make_entity_request_async(method,
                                                   entity_id,
                                                   add_path=add_path,
                                                   session=session,
                                                   **kwargs) as resp:
            return await resp.json()

    @contextlib.contextmanager
    def _stream_entity_request(self,
                               method: str,
                               entity_id: str,
                               add_path: str = '',
                               **kwargs):
        self._validate_entity_id(entity_id)
        try:
            with self._stream_request(method,
                                      self._build_entity_path(entity_id, add_path),
                                      **kwargs) as response:
                yield response
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise ItemNotFoundError(self.endpoint_base, {'id': entity_id}) from e
            raise
        except ItemNotFoundError as e:
            e.set_params(self.endpoint_base, {'id': entity_id})
            raise
        except ValidationError as e:
            cause = e.__cause__
            if isinstance(cause, httpx.HTTPStatusError) and cause.response.status_code == 404:
                raise ItemNotFoundError(self.endpoint_base, {'id': entity_id}) from e
            raise

    #: Optional cap on the per-request page size, for endpoints whose server
    #: route enforces a lower limit than the client default.
    _max_page_size: int | None = None

    def get_list(self, limit: int | None = None,
                 **kwargs) -> Sequence[T]:
        """Get entities with optional filtering.

        Returns:
            List of entity instances.

        Raises:
            httpx.HTTPStatusError: If the request fails.
        """
        new_kwargs = dict(kwargs)

        # Remove None values from the payload.
        for k in list(new_kwargs.keys()):
            if new_kwargs[k] is None:
                del new_kwargs[k]

        items_gen = self._make_request_with_pagination('GET', f'/{self.endpoint_base}',
                                                       return_field=self.endpoint_base,
                                                       limit=limit,
                                                       max_page_size=self._max_page_size,
                                                       **new_kwargs)

        all_items = []
        for resp, items in items_gen:
            all_items.extend(items)

        return [self._init_entity_obj(**item) for item in all_items]

    def get_all(self, limit: int | None = None) -> Sequence[T]:
        """Get all entities with optional pagination and filtering.

        Returns:
            List of entity instances

        Raises:
            httpx.HTTPStatusError: If the request fails
        """
        return self.get_list(limit=limit)

    @staticmethod
    def _validate_uuid(entity_id: str) -> None:
        if not _UUID_PATTERN.match(entity_id):
            raise ValueError(f"Invalid entity ID format: {entity_id!r}. Expected a UUID "
                             f"(e.g. '1b9f74fe-278e-48a9-82f4-5c3a6fcf2c50').")

    def get_by_id(self, entity_id: str) -> T:
        """Get a specific entity by its ID.

        Args:
            entity_id: Unique identifier for the entity. Must be a valid UUID
                (e.g. ``"1b9f74fe-278e-48a9-82f4-5c3a6fcf2c50"``).

        Returns:
            Entity instance.

        Raises:
            ValueError: If ``entity_id`` is not a valid UUID.
            ItemNotFoundError: If the entity is not found.
            httpx.HTTPStatusError: If the request fails for other reasons.
        """
        self._validate_entity_id(entity_id)
        response = self._make_entity_request('GET', entity_id)
        return self._init_entity_obj(**response.json())

    async def _create_async(self, entity_data: dict[str, Any]) -> str | Sequence[str | dict]:
        """Create a new entity.

        Args:
            entity_data: Dictionary containing entity data for creation.

        Returns:
            The id of the created entity.

        Raises:
            httpx.HTTPStatusError: If creation fails.
        """
        respdata = await self._make_request_async_json('POST',
                                                       f'/{self.endpoint_base}',
                                                       json=entity_data)
        if isinstance(respdata, dict) and 'error' in respdata:
            raise ServerError(respdata['error'])
        if isinstance(respdata, str):
            return respdata
        if isinstance(respdata, list):
            return respdata
        if isinstance(respdata, dict):
            return respdata.get('id')
        return respdata

    def _get_child_entities(self,
                            parent_entity: BaseEntity | str,
                            child_entity_name: str) -> httpx.Response:
        response = self._make_entity_request('GET', parent_entity,
                                             add_path=child_entity_name)
        return response


class DeletableEntityApi(EntityBaseApi[T]):
    """Extension of EntityBaseApi for entities that support soft deletion.

    This class adds methods to handle soft-deleted entities, allowing
    retrieval and restoration of such entities.
    """

    def delete(self, entity: str | T) -> None:
        """Delete an entity.

        Args:
            entity: Unique identifier for the entity to delete or the entity instance itself.

        Raises:
            httpx.HTTPStatusError: If deletion fails or entity not found
        """
        self._make_entity_request('DELETE', entity)

    def bulk_delete(self, entities: Sequence[str | T]) -> None:
        """Delete multiple entities.

        Args:
            entities: Sequence of unique identifiers for the entities to delete or the entity instances themselves.

        Raises:
            httpx.HTTPStatusError: If deletion fails or any entity not found
        """
        async def _delete_all_async():
            connector = self._create_aiohttp_connector(force_close=True)
            timeout = aiohttp.ClientTimeout(total=None, connect=60, sock_read=300)
            async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                tasks = [
                    self._delete_async(entity, session)
                    for entity in entities
                ]
                await asyncio.gather(*tasks)

        loop = asyncio.get_event_loop()
        loop.run_until_complete(_delete_all_async())

    async def _delete_async(self,
                            entity: str | BaseEntity,
                            session: aiohttp.ClientSession | None = None) -> None:
        """Asynchronously delete an entity by its ID.

        Args:
            entity: Unique identifier for the entity to delete or the entity instance itself.

        Raises:
            httpx.HTTPStatusError: If deletion fails or entity not found
        """
        async with self._make_entity_request_async('DELETE', entity,
                                                   session=session) as resp:
            await resp.text()  # Consume response to complete request

    # def get_deleted(self, **kwargs) -> Sequence[T]:
    #     pass

    # def restore(self, entity_id: str | BaseEntity) -> T:
    #     pass


class CreatableEntityApi(EntityBaseApi[T]):
    """Extension of EntityBaseApi for entities that support creation.

    This class adds methods to handle creation of new entities.
    """

    @overload
    def _create(self, entity_data: dict[str, Any],
                return_entity: Literal[True] = True,
                exists_ok: bool = False) -> T | list[T] | None: ...

    @overload
    def _create(self, entity_data: dict[str, Any],
                return_entity: Literal[False],
                exists_ok: bool = False) -> str | list | None: ...

    def _create(self, entity_data: dict[str, Any],
                return_entity: bool = False,
                exists_ok: bool = False) -> str | T | list | None:
        """Create a new entity.

        Args:
            entity_data: Dictionary containing entity data for creation.
            exists_ok: If ``True``, do not raise an error when the entity already exists
                (HTTP 409 Conflict). Instead, attempt to return the existing entity from
                the conflict response body. Returns ``None`` if the existing entity cannot
                be recovered from the response.

        Returns:
            The id of the created entity, or the entity instance when *return_entity* is
            ``True``. Returns ``None`` when *exists_ok* is ``True`` and the entity already
            existed but could not be recovered from the response.

        Raises:
            httpx.HTTPStatusError: If creation fails (or if the entity already exists and
                *exists_ok* is ``False``).
        """
        try:
            response = self._make_request('POST', f'/{self.endpoint_base}', json=entity_data)
        except httpx.HTTPStatusError as e:
            if exists_ok and e.response.status_code == 409:
                try:
                    existing_data = e.response.json()
                    if isinstance(existing_data, dict):
                        if return_entity:
                            try:
                                return self._init_entity_obj(**existing_data)
                            except Exception:
                                entity_id = existing_data.get('id')
                                if entity_id:
                                    return self.get_by_id(entity_id)
                        else:
                            return existing_data.get('id')
                except Exception:
                    pass
                return None
            raise
        respdata = response.json()
        if isinstance(respdata, str):
            if return_entity:
                return self.get_by_id(respdata)
            return respdata
        if isinstance(respdata, list):
            if return_entity:
                logger.warning("Current implementation is slow when returning entities on bulk create."
                               " Try ``return_entity=False`` for better performance.")
                return [self.get_by_id(item['id']) if isinstance(item, dict) and 'id' in item else self.get_by_id(item)
                        for item in respdata]
            return respdata
        if isinstance(respdata, dict):
            if return_entity:
                try:
                    return self._init_entity_obj(**respdata)
                except Exception:
                    logger.debug("Failed to init entity obj on create response. Falling back to get_by_id.")
                    return self.get_by_id(respdata.get('id'))
            return respdata.get('id')
        return respdata

    @overload
    def create(self, *args, return_entity: Literal[True] = True, exists_ok: bool = False, **kwargs) -> T: ...

    @overload
    def create(self, *args, return_entity: Literal[False], exists_ok: bool = False, **kwargs) -> str: ...

    def create(self, *args,
               return_entity: bool = True,
               exists_ok: bool = False,
               **kwargs) -> str | T:
        raise NotImplementedError("Subclasses must implement the create method with their own custom parameters")


class UpdatableEntityApi(EntityBaseApi[T]):
    # def update(self, entity_id: str, entity_data: dict[str, Any]):
    #     """Update an existing entity.

    #     Args:
    #         entity_id: Unique identifier for the entity.
    #         entity_data: Dictionary containing updated entity data.

    #     Returns:
    #         Updated entity instance.

    #     Raises:
    #         httpx.HTTPStatusError: If update fails or entity not found.
    #     """
    #     self._make_entity_request('PUT', entity_id, json=entity_data)

    def patch(self, entity: str | T, entity_data: dict[str, Any]):
        """Partially update an existing entity.

        Args:
            entity: Unique identifier for the entity or the entity instance.
            entity_data: Dictionary containing fields to update. Only provided fields will be updated.

        Returns:
            Updated entity instance.

        Raises:
            httpx.HTTPStatusError: If update fails or entity not found.
        """
        self._make_entity_request('PATCH', entity, json=entity_data)

    def partial_update(self, entity: str | T, entity_data: dict[str, Any]):
        """Alias for :py:meth:`patch` to partially update an entity."""
        return self.patch(entity, entity_data)


class CRUDEntityApi(CreatableEntityApi[T], UpdatableEntityApi[T], DeletableEntityApi[T]):
    """Full CRUD API handler for entities supporting create, read, update, delete operations."""
