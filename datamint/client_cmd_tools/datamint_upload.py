"""datamint upload command-line tool.

Uploads DICOM files, NIfTI volumes, images, videos, JSON metadata sidecars, and
associated segmentations to Datamint.
"""
from __future__ import annotations

import argparse
import contextlib
import difflib
import fnmatch
import logging
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Generator, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pydicom.errors
import yaml
from humanize import naturalsize
from medimgkit.dicom_utils import detect_dicomdir, is_dicom, is_dicom_report, parse_dicomdir_files
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table
from rich.text import Text

from datamint import Api, configs
from datamint import __version__ as datamint_version
from datamint.exceptions import (
    AuthenticationError,
    DatamintException,
    ItemNotFoundError,
    NetworkError,
    PermissionDeniedError,
    ServerError,
    ValidationError,
)
from datamint.utils.logging_utils import (
    ConsoleWrapperHandler,
    _create_console_theme,
    get_active_log_file,
    load_cmdline_logging_config,
)

if TYPE_CHECKING:
    from datamint.entities import Project

# Create two loggers: one for the developer and one for the user
_LOGGER = logging.getLogger(__name__)
_USER_LOGGER = logging.getLogger('user_logger')
logging.getLogger('pydicom').setLevel(logging.ERROR)
CONSOLE: Console | None = None

MAX_RECURSION_LIMIT = 1000
_MAX_SAMPLES_PER_ERROR_GROUP = 5
_MAX_PROJECTS_LISTED = 10
_UUID_PATTERN = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.I)

# Compound medical/archive extensions treated as a single extension for display and filtering
_COMPOUND_EXTENSIONS = (
    '.nii.gz',
    '.nrrd.gz',
    '.mha.gz',
    '.mhd.gz',
    '.dcm.gz',
    '.tar.gz',
    '.tar.bz2',
    '.tar.xz',
)

# Default extensions to exclude when --include-extensions is not specified
DEFAULT_EXCLUDED_EXTENSIONS = [
    '.txt', '.json', '.xml', '.docx', '.doc', '.pdf', '.xlsx', '.xls', '.csv', '.tsv',
    '.log', '.ini', '.cfg', '.conf', '.yaml', '.yml', '.md', '.rst', '.html', '.htm',
    '.exe', '.bat', '.sh', '.py', '.js', '.css',
    '.sql', '.bak', '.tmp', '.temp', '.lock', '.DS_Store', '.gitignore',
]


class DatamintUploadCliError(Exception):
    """Expected, user-facing CLI error with an optional actionable hint."""

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint


@dataclass
class FileDiscoveryStats:
    """Tracks why paths were skipped during discovery and filtering."""

    subdirs_skipped: int = 0
    system_files_skipped: int = 0
    broken_symlinks_skipped: int = 0
    empty_files_skipped: int = 0
    unreadable_paths: list[str] = field(default_factory=list)
    default_excluded_counts: dict[str, int] = field(default_factory=dict)
    user_excluded_counts: dict[str, int] = field(default_factory=dict)
    dicom_reports_excluded: int = 0

    @property
    def total_filtered_files(self) -> int:
        return (
            self.system_files_skipped
            + self.broken_symlinks_skipped
            + self.empty_files_skipped
            + sum(self.default_excluded_counts.values())
            + sum(self.user_excluded_counts.values())
            + self.dicom_reports_excluded
        )


@dataclass
class _UploadPlan:
    """Resolved target metadata produced by read-only pre-flight checks."""

    project: Project | None = None
    create_project_pending: bool = False
    worklist_name: str | None = None
    worklist_exists: bool | None = None
    ai_model_name: str | None = None
    ai_model_exists: bool | None = None
    has_dicom: bool = False
    anonymize: bool = False


def _get_console() -> Console:
    global CONSOLE
    if CONSOLE is None:
        handler = next((h for h in _USER_LOGGER.handlers if isinstance(h, ConsoleWrapperHandler)), None)
        CONSOLE = handler.console if handler is not None else Console(theme=_create_console_theme())
    return CONSOLE


def _is_interactive_stdin() -> bool:
    try:
        return sys.stdin.isatty()
    except Exception:
        return False


def _format_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {rem}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m {rem}s"


def _get_file_extension(path: str | Path) -> str:
    """Return the normalized lowercase extension, preserving compound extensions like '.nii.gz'."""
    p = Path(path)
    name_lower = p.name.lower()
    for ext in _COMPOUND_EXTENSIONS:
        if name_lower.endswith(ext):
            return ext
    return p.suffix.lower()


def _normalize_extensions(exts_list: Iterable[str]) -> list[str]:
    """Normalize user-provided extension tokens (split commas, trim whitespace, lowercase, leading dot)."""
    normalized: list[str] = []
    for raw in exts_list:
        for token in raw.split(','):
            ext = token.strip().lower()
            if ext and not ext.startswith('.'):
                ext = '.' + ext
            if ext not in normalized:
                normalized.append(ext)
    return normalized


def _matches_any_extension(path: Path, normalized_exts: list[str]) -> bool:
    name_lower = path.name.lower()
    file_ext = _get_file_extension(path)
    raw_suffix = path.suffix.lower()
    for ext in normalized_exts:
        if ext == '':
            if file_ext == '':
                return True
        elif '.' in ext[1:]:
            if name_lower.endswith(ext):
                return True
        else:
            if file_ext == ext or raw_suffix == ext:
                return True
    return False


def _get_minimal_distinguishing_paths(file_paths: list[str]) -> dict[str, str]:
    """Generate minimal distinguishing paths to avoid ambiguity when multiple files share a basename."""
    if not file_paths:
        return {}

    paths = [Path(fp).resolve() for fp in file_paths]
    result: dict[str, str] = {}

    basename_groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for i, path in enumerate(paths):
        basename_groups[path.name].append((i, path))

    for basename, path_list in basename_groups.items():
        if len(path_list) == 1:
            idx, _ = path_list[0]
            result[file_paths[idx]] = basename
        else:
            path_parts_list = [path.parts for _, path in path_list]
            max_depth_needed = 1
            for depth in range(1, max(len(parts) for parts in path_parts_list) + 1):
                suffixes = [
                    '/'.join(parts) if depth >= len(parts) else '/'.join(parts[-depth:])
                    for parts in path_parts_list
                ]
                if len(set(suffixes)) == len(suffixes):
                    max_depth_needed = depth
                    break

            for (idx, _), parts in zip(path_list, path_parts_list):
                distinguishing_path = (
                    '/'.join(parts) if max_depth_needed >= len(parts) else '/'.join(parts[-max_depth_needed:])
                )
                result[file_paths[idx]] = distinguishing_path

    return result


def _read_segmentation_names(segmentation_names_path: str | Path) -> dict:
    """Read a segmentation names file (YAML or CSV/TSV/TXT) and return its parsed metadata."""
    segmentation_names_path = Path(segmentation_names_path)
    suffix = segmentation_names_path.suffix.lower()
    try:
        if suffix in ('.yaml', '.yml'):
            with open(segmentation_names_path, 'r', encoding='utf-8') as f:
                metadata = yaml.safe_load(f)
            if not isinstance(metadata, dict):
                raise DatamintUploadCliError(
                    f"Segmentation names file '{segmentation_names_path}' is empty or not a valid YAML mapping.",
                    hint='Expected keys "segmentation_names" and/or "class_names".',
                )
        elif suffix in ('.csv', '.tsv', '.txt'):
            df = pd.read_csv(
                segmentation_names_path,
                header=None,
                index_col=0,
                sep=None,
                engine='python',
            )
            if df.empty:
                raise DatamintUploadCliError(
                    f"Segmentation names file '{segmentation_names_path}' contains no rows."
                )
            df = df.rename(columns={1: 'r', 2: 'g', 3: 'b', df.columns[-1]: 'name'})
            metadata = {'class_names': df['name'].to_dict()}
        else:
            raise DatamintUploadCliError(
                f"Unsupported segmentation names file format: '{segmentation_names_path.suffix or '(none)'}'.",
                hint="Use a .yaml/.yml file or an ITK-SNAP label table (.csv/.tsv/.txt).",
            )
    except DatamintUploadCliError:
        raise
    except (OSError, yaml.YAMLError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as e:
        raise DatamintUploadCliError(
            f"Failed to read segmentation names file '{segmentation_names_path}': {e}"
        ) from e

    if 'segmentation_names' in metadata:
        if not isinstance(metadata['segmentation_names'], list):
            raise DatamintUploadCliError(
                f"'segmentation_names' in '{segmentation_names_path}' must be a list of strings."
            )
        metadata['segmentation_names'] = sorted(metadata['segmentation_names'], key=len)

    return metadata


def _is_valid_path_argparse(x: str) -> str:
    """argparse type that verifies the path exists."""
    if not os.path.exists(x):
        raise argparse.ArgumentTypeError(f"Path does not exist: {x}")
    return x


def _tuple_int_type(x: str) -> tuple[int, int]:
    """argparse type that converts two hexadecimal integers into a (group, element) tuple."""
    try:
        x_processed = tuple(int(i, 16) for i in x.strip('()').split(','))
        if len(x_processed) != 2:
            raise ValueError
        return (x_processed[0], x_processed[1])
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Values must be two hexadecimal integers separated by a comma. Example: (0x0008, 0x0050)"
        )


def _mungfilename_type(arg: str) -> str | list[int]:
    if arg.lower() == 'all':
        return 'all'
    try:
        ret = list(map(int, arg.split(',')))
        if any(i <= 0 for i in ret):
            raise ValueError
        return ret
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Invalid value for --mungfilename. Expected 'all' or comma-separated positive integers."
        )


def _is_system_file(path: Path) -> bool:
    """Check if a file is a system file that should be ignored."""
    ignored_patterns = [
        '.DS_Store',
        'Thumbs.db',
        '.git',
        '__pycache__',
        '*.pyc',
        '.svn',
        '.tmp',
        '~*',
        '._*',
    ]

    system_folders = ['__MACOSX', '$RECYCLE.BIN', 'System Volume Information']
    if any(folder in path.parts for folder in system_folders):
        return True

    return any(fnmatch.fnmatch(path.name, pattern) for pattern in ignored_patterns)


def walk_to_depth(
    path: str | Path,
    depth: int,
    exclude_pattern: str | None = None,
    *,
    stats: FileDiscoveryStats | None = None,
) -> Generator[Path, None, None]:
    path = Path(path)

    # Check for DICOMDIR first at current directory level
    dicomdir_path = detect_dicomdir(path)
    if dicomdir_path is not None:
        try:
            _USER_LOGGER.info(f"Found DICOMDIR file at {path}. Using it as authoritative source for file listing.")
            dicom_files = parse_dicomdir_files(dicomdir_path)
            yield from dicom_files
            return
        except Exception as e:
            _USER_LOGGER.warning(f"Failed to parse DICOMDIR at {path}: {e}. Falling back to directory scan.")

    try:
        children = sorted(path.iterdir(), key=lambda p: p.name)
    except OSError as e:
        _USER_LOGGER.warning(f"Skipping unreadable directory {path}: {e}")
        if stats is not None:
            stats.unreadable_paths.append(str(path))
        return

    for child in children:
        if _is_system_file(child):
            if stats is not None:
                stats.system_files_skipped += 1
            continue

        if child.is_symlink() and not child.exists():
            _USER_LOGGER.warning(f"Skipping broken symlink: {child}")
            if stats is not None:
                stats.broken_symlinks_skipped += 1
            continue

        try:
            is_dir = child.is_dir()
        except OSError as e:
            _USER_LOGGER.warning(f"Skipping unreadable path {child}: {e}")
            if stats is not None:
                stats.unreadable_paths.append(str(child))
            continue

        if is_dir:
            if depth != 0:
                if exclude_pattern is not None and fnmatch.fnmatch(child.name, exclude_pattern):
                    continue
                yield from walk_to_depth(child, depth - 1, exclude_pattern, stats=stats)
            elif stats is not None:
                stats.subdirs_skipped += 1
        else:
            yield child


def filter_files(
    files_path: Iterable[Path],
    include_extensions: list[str] | None = None,
    exclude_extensions: list[str] | None = None,
    *,
    stats: FileDiscoveryStats | None = None,
    default_excluded_extensions: Iterable[str] | None = None,
) -> list[Path]:
    files_list = list(files_path)

    # Filter out files smaller than 4 bytes (guarding against unreadable files)
    sized_files: list[Path] = []
    empty_count = 0
    for f in files_list:
        try:
            size = f.stat().st_size
        except OSError as e:
            _USER_LOGGER.warning(f"Skipping unreadable file {f}: {e}")
            if stats is not None:
                stats.unreadable_paths.append(str(f))
            continue
        if size < 4:
            empty_count += 1
        else:
            sized_files.append(f)

    if empty_count > 0:
        if stats is not None:
            stats.empty_files_skipped += empty_count
        else:
            _USER_LOGGER.info(f"Filtered out {empty_count} empty file(s)")

    files_list = sized_files

    if include_extensions is not None:
        norm_include = _normalize_extensions(include_extensions)
        kept: list[Path] = []
        for f in files_list:
            if _matches_any_extension(f, norm_include):
                kept.append(f)
            elif stats is not None:
                ext_label = _get_file_extension(f) or '(no extension)'
                stats.user_excluded_counts[ext_label] = stats.user_excluded_counts.get(ext_label, 0) + 1
        files_list = kept

    if exclude_extensions is not None:
        norm_exclude = _normalize_extensions(exclude_extensions)
        norm_defaults = (
            _normalize_extensions(default_excluded_extensions)
            if default_excluded_extensions is not None
            else []
        )
        kept = []
        for f in files_list:
            if _matches_any_extension(f, norm_exclude):
                if stats is not None:
                    ext_label = _get_file_extension(f) or '(no extension)'
                    if norm_defaults and _matches_any_extension(f, norm_defaults):
                        stats.default_excluded_counts[ext_label] = (
                            stats.default_excluded_counts.get(ext_label, 0) + 1
                        )
                    else:
                        stats.user_excluded_counts[ext_label] = (
                            stats.user_excluded_counts.get(ext_label, 0) + 1
                        )
            else:
                kept.append(f)
        files_list = kept

    return files_list


def handle_api_key() -> str | None:
    """Check for a configured API key; prompt interactively if missing."""
    from datamint.client_cmd_tools.datamint_config import ask_api_key

    api_key = configs.get_value(configs.APIKEY_KEY)
    if api_key is None:
        if not _is_interactive_stdin():
            return None
        _USER_LOGGER.info("API key not found. Please provide it:")
        api_key = ask_api_key(ask_to_save=True)

    return api_key


def _find_segmentation_files(
    segmentation_root_path: str,
    images_files: list[str],
    segmentation_metainfo: dict | None = None,
) -> list[dict | None]:
    """Find segmentation files that match the image files based on folder structure."""
    segnames = None
    classnames = None
    if segmentation_metainfo is not None:
        if 'segmentation_names' in segmentation_metainfo:
            segnames = sorted(segmentation_metainfo['segmentation_names'], key=len)
        classnames = segmentation_metainfo.get('class_names', None)
        if classnames is not None:
            _LOGGER.debug(f"Number of class names: {len(classnames)}")

    if len(images_files) == 1 and os.path.isfile(images_files[0]) and os.path.isfile(segmentation_root_path):
        ret: list[dict | None] = [{'files': [segmentation_root_path]}]
        if classnames is not None:
            ret[0]['names'] = classnames  # type: ignore[index]
        elif segnames:
            ret[0]['names'] = segnames  # type: ignore[index]
        _LOGGER.debug(f"Returning segmentation files: {ret}")
        return ret

    segmentation_files: list[dict | None] = []
    acceptable_extensions = ['.nii.gz', '.nii', '.png']
    seg_root = Path(segmentation_root_path).absolute()

    for imgpath in images_files:
        imgpath_parent = Path(imgpath).absolute().parent
        common_parent_parts: list[str] = []
        for imgpath_part, segpath_part in zip(imgpath_parent.parts, seg_root.parent.parts):
            if imgpath_part != segpath_part:
                break
            common_parent_parts.append(imgpath_part)
        common_parent = Path('/') if len(common_parent_parts) == 0 else Path(*common_parent_parts)

        path_structure = Path(*imgpath_parent.relative_to(common_parent).parts[1:])
        real_seg_root_path = common_parent / Path(seg_root.relative_to(common_parent).parts[0])
        seg_path = real_seg_root_path / path_structure

        seg_files = [fname for ext in acceptable_extensions for fname in seg_path.glob(f'*{ext}')]
        if len(seg_files) == 0:
            filename = Path(imgpath).stem
            seg_path = seg_path / filename
            seg_files = [fname for ext in acceptable_extensions for fname in seg_path.glob(f'*{ext}')]

        if len(seg_files) > 0:
            seginfo: dict[str, Any] = {'files': [str(f) for f in seg_files]}

            frame_indices = []
            for segfile in seg_files:
                if segfile.suffix == '.png':
                    try:
                        frame_index: int | None = int(segfile.stem)
                    except ValueError:
                        frame_index = None
                    frame_indices.append(frame_index)

            if len(frame_indices) > 0:
                seginfo['frame_index'] = frame_indices

            snames_associated = []
            for segfile in seg_files:
                for ext in ['.yaml', '.yml', '.csv']:
                    if str(segfile).endswith('nii.gz'):
                        metadata_file = segfile.with_suffix('').with_suffix(ext)
                        if not metadata_file.exists():
                            metadata_file = segfile.with_suffix(ext)
                    else:
                        metadata_file = segfile.with_suffix(ext)
                    if metadata_file.exists():
                        _LOGGER.debug(f"Found metadata file: {metadata_file}")
                        try:
                            new_segmentation_metainfo = _read_segmentation_names(metadata_file)
                            cur_segnames = new_segmentation_metainfo.get('segmentation_names', segnames)
                            cur_classnames = new_segmentation_metainfo.get('class_names', classnames)
                            break
                        except Exception as e:
                            _LOGGER.warning(f"Error reading metadata file {metadata_file}: {e}")
                else:
                    cur_segnames = segnames
                    cur_classnames = classnames

                if cur_segnames is None:
                    _LOGGER.debug(f'adding {cur_classnames}')
                    snames_associated.append(cur_classnames)
                else:
                    for segname in cur_segnames:
                        if segname in str(segfile):
                            if cur_classnames is not None:
                                new_segname: Any = {
                                    cid: f'{segname}_{cname}' for cid, cname in cur_classnames.items()
                                }
                                new_segname.update({'default': segname})
                            else:
                                new_segname = segname
                            snames_associated.append(new_segname)
                            break
                    else:
                        _USER_LOGGER.warning(f"Segmentation file {segfile} does not match any segmentation name.")
                        snames_associated.append(None)

            if len(snames_associated) > 0:
                seginfo['names'] = snames_associated

            segmentation_files.append(seginfo)
        else:
            segmentation_files.append(None)

    return segmentation_files


def _find_json_metadata(file_path: str | Path) -> str | None:
    """Find a JSON sidecar file with the same base name as the given file."""
    file_path = Path(file_path)

    if file_path.name.lower().endswith('.nii.gz'):
        base_name = file_path.name[:-7]
        json_path = file_path.parent / f"{base_name}.json"
    else:
        json_path = file_path.with_suffix('.json')

    if json_path.exists() and json_path.is_file():
        _LOGGER.debug(f"Found JSON metadata file: {json_path}")
        return str(json_path)

    return None


def _collect_metadata_files(files_path: list[str], auto_detect_json: bool) -> tuple[list[str | None], list[str]]:
    """Collect JSON metadata sidecars for NIfTI files and remove them from the main upload list."""
    if not auto_detect_json:
        return [None] * len(files_path), files_path

    metadata_files: list[str | None] = []
    used_json_files: set[str] = set()
    nifti_extensions = ('.nii', '.nii.gz')

    for file_path in files_path:
        if file_path.lower().endswith(nifti_extensions):
            json_file = _find_json_metadata(file_path)
            metadata_files.append(json_file)
            if json_file is not None:
                used_json_files.add(json_file)
        else:
            metadata_files.append(None)

    filtered_files_path = [f for f in files_path if f not in used_json_files]
    if used_json_files:
        _LOGGER.debug(f"Filtering out {len(used_json_files)} JSON metadata files from main upload list")
        filtered_metadata_files = [
            meta for orig_file, meta in zip(files_path, metadata_files) if orig_file not in used_json_files
        ]
        metadata_files = filtered_metadata_files

    return metadata_files, filtered_files_path


def _get_files_from_path(
    path: str | Path,
    recursive_depth: int | None = None,
    exclude_pattern: str | None = None,
    include_extensions: list[str] | None = None,
    exclude_extensions: list[str] | None = None,
    *,
    stats: FileDiscoveryStats | None = None,
    default_excluded_extensions: Iterable[str] | None = None,
) -> list[str]:
    """Get files from a path with recursive DICOMDIR detection and filtering."""
    resolved = Path(path).resolve()

    if resolved.is_file():
        return [str(resolved)]

    if recursive_depth is None:
        depth = 0
    elif recursive_depth < 0:
        depth = MAX_RECURSION_LIMIT
    else:
        depth = min(MAX_RECURSION_LIMIT, recursive_depth)

    file_paths = walk_to_depth(resolved, depth, exclude_pattern, stats=stats)
    filtered_files = filter_files(
        file_paths,
        include_extensions,
        exclude_extensions,
        stats=stats,
        default_excluded_extensions=default_excluded_extensions,
    )
    return [str(f.resolve()) for f in filtered_files]


def _format_ext_counts_inline(ext_counts: dict[str, int], limit: int = 5) -> str:
    sorted_items = sorted(ext_counts.items(), key=lambda x: x[1], reverse=True)
    shown = [f"{ext}: {count}" for ext, count in sorted_items[:limit]]
    if len(sorted_items) > limit:
        shown.append(f"+{len(sorted_items) - limit} more")
    return ', '.join(shown)


def _build_no_files_error(path: str, args: argparse.Namespace, stats: FileDiscoveryStats) -> DatamintUploadCliError:
    """Build a specific, actionable error when no uploadable files were found."""
    if stats.subdirs_skipped > 0 and args.recursive is None:
        msg = (
            f"No uploadable files found directly in '{path}', "
            f"but {stats.subdirs_skipped} subdirectory(ies) were skipped."
        )
        return DatamintUploadCliError(msg, hint="Use -r / --recursive to include files in subdirectories.")

    if stats.default_excluded_counts:
        total = sum(stats.default_excluded_counts.values())
        breakdown = _format_ext_counts_inline(stats.default_excluded_counts)
        msg = f"All {total} file(s) in '{path}' were excluded by default non-medical extension filters ({breakdown})."
        return DatamintUploadCliError(
            msg,
            hint="Pass --no-default-exclusions or --include-extensions <ext> to upload them.",
        )

    if stats.user_excluded_counts:
        total = sum(stats.user_excluded_counts.values())
        breakdown = _format_ext_counts_inline(stats.user_excluded_counts)
        msg = f"No files in '{path}' matched your extension filter (skipped {total} file(s): {breakdown})."
        return DatamintUploadCliError(
            msg,
            hint="Check your --include-extensions / --exclude-extensions flags.",
        )

    if stats.empty_files_skipped > 0:
        return DatamintUploadCliError(
            f"All {stats.empty_files_skipped} file(s) in '{path}' were empty (< 4 bytes)."
        )

    if stats.system_files_skipped > 0 or stats.broken_symlinks_skipped > 0:
        return DatamintUploadCliError(
            f"No uploadable files found in '{path}' (only system files or broken symlinks were present)."
        )

    if stats.unreadable_paths:
        return DatamintUploadCliError(
            f"No uploadable files found in '{path}' ({len(stats.unreadable_paths)} path(s) could not be read).",
            hint="Check filesystem permissions for the target directory.",
        )

    return DatamintUploadCliError(f"No uploadable files found in '{path}' (directory is empty).")


def _inspect_dicom_files(
    files_path: list[str],
    metadata_files: list[str | None],
    segfiles: list[dict | None] | None,
    stats: FileDiscoveryStats,
) -> tuple[list[str], list[str | None], list[dict | None] | None, bool]:
    """Detect whether any file is a DICOM and filter out DICOM Structured Reports up front.

    Filtering DICOM reports here keeps ``files_path`` aligned 1:1 with the results
    returned by ``upload_resources(..., discard_dicom_reports=False)`` and exposes
    the discarded count in the pre-upload summary.
    """
    kept_files: list[str] = []
    kept_meta: list[str | None] = []
    kept_segs: list[dict | None] | None = [] if segfiles is not None else None
    has_dicom = False

    for i, f in enumerate(files_path):
        file_is_dicom = False
        try:
            file_is_dicom = bool(is_dicom(f))
        except Exception as e:
            _LOGGER.debug(f"Could not inspect DICOM header for {f}: {e}")

        if file_is_dicom:
            is_report = False
            try:
                is_report = bool(is_dicom_report(f))
            except Exception as e:
                _LOGGER.debug(f"Could not check DICOM report status for {f}: {e}")

            if is_report:
                stats.dicom_reports_excluded += 1
                continue
            has_dicom = True

        kept_files.append(f)
        kept_meta.append(metadata_files[i])
        if kept_segs is not None and segfiles is not None:
            kept_segs.append(segfiles[i])

    return kept_files, kept_meta, kept_segs, has_dicom


def _build_parser(subparsers: argparse._SubParsersAction | None = None) -> argparse.ArgumentParser:
    """Build the argument parser.

    When ``subparsers`` is given, the parser is registered as an ``upload`` subparser
    (used by ``datamint``'s combined completion tree) instead of a standalone parser.
    """
    kwargs: dict[str, Any] = {
        'description': 'Upload DICOM files, NIfTI volumes, images, videos, and segmentations to Datamint.',
        'epilog': """
Examples:
  datamint upload ./dicoms -r --project MyProject
                                           # Recursively upload DICOMs into a project
  datamint upload ./scans --project MyProject --dry-run
                                           # Validate targets and preview files without uploading
  datamint upload ./images -r --include-extensions nii.gz --segmentation-path ./masks --project MyProject
                                           # Upload NIfTI volumes with matching segmentations
  datamint upload ./study --channel batch_1 --tag ct --publish -y
                                           # Non-interactive upload to a channel with tags

More Documentation: https://sonanceai.github.io/datamint-python-api/command_line_tools.html
        """,
        'formatter_class': argparse.RawDescriptionHelpFormatter,
    }
    if subparsers is not None:
        parser = subparsers.add_parser('upload', **kwargs)
    else:
        parser = argparse.ArgumentParser(**kwargs)

    source_group = parser.add_argument_group('Source & filtering')
    source_group.add_argument(
        'path',
        nargs='?',
        type=_is_valid_path_argparse,
        metavar='PATH',
        help='Path to the resource file or directory to upload.',
    )
    source_group.add_argument(
        '--path',
        dest='path_flag',
        type=_is_valid_path_argparse,
        metavar='PATH',
        help='Path to the resource file or directory (alternative to positional argument).',
    )
    source_group.add_argument(
        '-r', '--recursive',
        nargs='?',
        const=-1,
        type=int,
        metavar='DEPTH',
        help='Recurse into subdirectories. Optionally specify a maximum recursion depth.',
    )
    source_group.add_argument(
        '--exclude',
        type=str,
        metavar='PATTERN',
        help='Exclude subdirectories matching a glob pattern (e.g. "*_not_to_upload").',
    )
    source_group.add_argument(
        '--include-extensions',
        type=str,
        nargs='+',
        metavar='EXT',
        help='Only upload files with these extensions (case-insensitive, supports compound extensions like nii.gz). '
             'Example: --include-extensions dcm nii.gz png',
    )
    source_group.add_argument(
        '--exclude-extensions',
        type=str,
        nargs='+',
        metavar='EXT',
        help='Exclude files with these extensions (added to the default exclusions unless '
             '--no-default-exclusions is set). Example: --exclude-extensions txt csv',
    )
    source_group.add_argument(
        '--no-default-exclusions',
        dest='no_default_exclusions',
        action='store_true',
        default=False,
        help='Disable the default non-medical file extension exclusions (.txt, .json, .md, etc.).',
    )
    source_group.add_argument(
        '--auto-detect-json',
        action='store_true',
        default=True,
        help='Automatically attach JSON metadata sidecars sharing the base name of NIfTI files (enabled by default).',
    )
    source_group.add_argument(
        '--no-auto-detect-json',
        dest='auto_detect_json',
        action='store_false',
        help='Disable automatic detection of JSON metadata sidecars for NIfTI files.',
    )

    dest_group = parser.add_argument_group('Destination & metadata')
    dest_group.add_argument(
        '--project',
        type=str,
        required=False,
        help='Project name or ID to add the uploaded resources to (implies --publish).',
    )
    dest_group.add_argument(
        '--channel', '--name',
        type=str,
        required=False,
        help='Channel name (arbitrary) for organizing uploaded resources in the platform.',
    )
    dest_group.add_argument(
        '--tag',
        type=str,
        action='append',
        help='Tag name to apply to all uploaded files (may be repeated).',
    )
    dest_group.add_argument(
        '--publish',
        action='store_true',
        help='Publish uploaded resources directly ("published" status instead of "inbox").',
    )
    dest_group.add_argument(
        '--worklist',
        type=str,
        required=False,
        metavar='NAME_OR_ID',
        help='Worklist of --project to link uploaded segmentations to, by name or ID. '
             'A name not found in the project creates a new worklist. '
             f'Default: "{configs.DEFAULT_UPLOAD_WORKLIST_NAME}".',
    )

    dicom_group = parser.add_argument_group('DICOM & filename options')
    dicom_group.add_argument(
        '--retain-pii',
        action='store_true',
        help='Do not anonymize DICOM files before uploading.',
    )
    dicom_group.add_argument(
        '--retain-attribute',
        type=_tuple_int_type,
        action='append',
        default=[],
        metavar='(GGGG,EEEE)',
        help='Retain a specific DICOM tag during anonymization as two hexadecimal integers. '
             'Example: "(0x0008, 0x0050)" or "(0008, 0050)"',
    )
    dicom_group.add_argument(
        '--no-assemble-dicoms',
        dest='assemble_dicoms',
        action='store_false',
        default=True,
        help='Do not assemble DICOM slices into series before uploading (default: assemble them).',
    )
    dicom_group.add_argument(
        '--mungfilename',
        type=_mungfilename_type,
        help='Customize uploaded filenames using parent folder names ("all" or comma-separated positive integers).',
    )

    seg_group = parser.add_argument_group('Segmentations & AI')
    seg_group.add_argument(
        '--segmentation-path', '--segmentation_path',
        dest='segmentation_path',
        type=_is_valid_path_argparse,
        metavar='PATH',
        required=False,
        help='Path to the segmentation file or directory mirroring the image folder structure.',
    )
    seg_group.add_argument(
        '--segmentation-names', '--segmentation_names',
        dest='segmentation_names',
        type=_is_valid_path_argparse,
        metavar='FILE',
        required=False,
        help='Path to a YAML or ITK-SNAP CSV/TSV file defining segmentation/class names.',
    )
    seg_group.add_argument(
        '--transpose-segmentation',
        action='store_true',
        default=False,
        help='Transpose segmentation dimensions to match the image dimensions.',
    )
    seg_group.add_argument(
        '--ai-model',
        type=str,
        required=False,
        metavar='MODEL_NAME',
        dest='ai_model',
        help='AI model name to associate with uploaded segmentations (created automatically if missing).',
    )
    seg_group.add_argument(
        '--ai-segmentations',
        choices=['editable', 'viewable'],
        default='editable',
        dest='ai_segmentations',
        help='With --ai-model, how annotators see AI segmentations in the worklist: '
             'editable starting point (default) or read-only.',
    )

    exec_group = parser.add_argument_group('Execution & output')
    exec_group.add_argument(
        '--dry-run',
        action='store_true',
        default=False,
        help='Validate credentials, server targets, and local files, then print the upload summary without uploading.',
    )
    exec_group.add_argument(
        '-y', '--yes',
        action='store_true',
        help='Automatically answer yes to the upload confirmation prompt.',
    )
    exec_group.add_argument(
        '--on-error',
        choices=('skip', 'stop'),
        default='skip',
        dest='on_error',
        help='How to handle per-file upload errors: "skip" (default) continues uploading remaining files; '
             '"stop" aborts on the first failure.',
    )
    exec_group.add_argument('--verbose', action='store_true', help='Print debug messages and full tracebacks.', default=False)
    exec_group.add_argument('--version', action='version', version=f'%(prog)s {datamint_version}')

    return parser


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = _build_parser()
    if argv is None:
        import argcomplete
        argcomplete.autocomplete(parser)
    args = parser.parse_args(argv)

    if args.path is not None and args.path_flag is not None:
        parser.error("Both positional PATH and --path flag were provided. Use only one.")
    elif args.path is not None:
        final_path = args.path
    elif args.path_flag is not None:
        final_path = args.path_flag
    else:
        parser.error("PATH argument is required. Provide it as a positional argument or use --path.")

    args.path = final_path

    if args.retain_pii and len(args.retain_attribute) > 0:
        parser.error("Cannot use --retain-pii and --retain-attribute together.")

    if args.worklist is not None and args.project is None:
        parser.error("--worklist requires --project: a worklist belongs to a project.")

    if args.include_extensions is not None and args.exclude_extensions is not None:
        parser.error("--include-extensions and --exclude-extensions are mutually exclusive.")

    return args


def _configure_logging(verbose: bool) -> None:
    if verbose:
        root_handlers = logging.getLogger().handlers
        if root_handlers:
            root_handlers[0].setLevel(logging.DEBUG)
        logging.getLogger('datamint').setLevel(logging.DEBUG)
        _LOGGER.setLevel(logging.DEBUG)
        _USER_LOGGER.setLevel(logging.DEBUG)


@contextlib.contextmanager
def _suppress_sdk_console_logs(verbose: bool) -> Iterator[None]:
    """Mute datamint console error logs during tqdm progress bars (file logs remain intact)."""
    if verbose:
        yield
        return

    datamint_logger = logging.getLogger('datamint')
    saved_levels: list[tuple[logging.Handler, int]] = []
    for handler in datamint_logger.handlers:
        if not isinstance(handler, logging.FileHandler):
            saved_levels.append((handler, handler.level))
            handler.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        for handler, prev_level in saved_levels:
            handler.setLevel(prev_level)


def _format_exception_for_user(exc: Exception, *, api_url: str | None = None) -> tuple[str, str | None]:
    """Convert an exception into a concise user-facing message and actionable hint."""
    if isinstance(exc, DatamintUploadCliError):
        return exc.message, exc.hint

    if isinstance(exc, AuthenticationError):
        return (
            f"Authentication failed: {exc}",
            "Check or update your API key with 'datamint config'.",
        )

    if isinstance(exc, PermissionDeniedError):
        return (
            f"Permission denied: {exc}",
            "Verify that your account has permission to upload to the target project or workspace.",
        )

    if isinstance(exc, NetworkError):
        target = f" ({api_url})" if api_url else ""
        return (
            f"Could not connect to Datamint{target}: {exc}",
            "Check your network connection and server URL with 'datamint config'.",
        )

    if isinstance(exc, ValidationError):
        return (
            f"Server rejected the request: {exc}",
            "Verify that your file format, flags, and metadata are supported.",
        )

    if isinstance(exc, ServerError):
        return (
            f"{exc}",
            "This is a server-side error. Try again shortly or share the log file with support.",
        )

    if isinstance(exc, pydicom.errors.InvalidDicomError):
        return (
            f"Invalid DICOM file: {exc}",
            "Verify DICOM file integrity or exclude non-DICOM files with --exclude-extensions.",
        )

    if isinstance(exc, NotImplementedError):
        msg = str(exc)
        hint = (
            "Re-run with --no-assemble-dicoms when uploading segmentations alongside multi-slice DICOMs."
            if 'assembling dicoms' in msg.lower()
            else None
        )
        return msg, hint

    if isinstance(exc, ItemNotFoundError):
        return str(exc), None

    if isinstance(exc, DatamintException):
        return str(exc), None

    if isinstance(exc, OSError):
        return f"File system error: {exc}", "Check that all input paths exist and are readable."

    return str(exc) or type(exc).__name__, None


def _categorize_upload_error(exc: Exception) -> tuple[str, str, str | None]:
    """Classify a per-file upload exception into (category, concise_reason, hint)."""
    msg = str(exc).strip() or type(exc).__name__

    if isinstance(exc, AuthenticationError):
        return "Authentication error", msg, "Verify your API key with 'datamint config'."
    if isinstance(exc, PermissionDeniedError):
        return "Permission denied", msg, "Check your account's upload permissions for this project/workspace."
    if isinstance(exc, ValidationError):
        return "Validation error", msg, "Check that the file format and metadata are supported."
    if isinstance(exc, pydicom.errors.InvalidDicomError):
        return "Invalid DICOM", msg, "Verify DICOM file integrity or exclude invalid files with --exclude-extensions."
    if isinstance(exc, (NetworkError, TimeoutError)):
        return "Network / timeout error", msg, "Check your network connection and retry."
    if isinstance(exc, ServerError):
        return "Server error", msg, "Server-side error; retry later or share the log file with support."
    if isinstance(exc, OSError):
        return "Local file error", msg, "Check that the file exists and is readable."
    return type(exc).__name__, msg, None


def _group_upload_failures(
    files_path: list[str],
    results: list[str | Exception],
    distinguishing_paths: dict[str, str],
) -> list[dict[str, Any]]:
    """Group failed uploads by (category, message) preserving first-seen order."""
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for f, r in zip(files_path, results):
        if not isinstance(r, Exception):
            continue
        category, reason, hint = _categorize_upload_error(r)
        key = (category, reason)
        if key not in groups:
            groups[key] = {
                'category': category,
                'reason': reason,
                'hint': hint,
                'files': [],
            }
        groups[key]['files'].append(distinguishing_paths.get(f, os.path.basename(f)))
    return list(groups.values())


def _resolve_project_preflight(
    api: Api,
    project_name: str,
    *,
    allow_interactive_create: bool,
    dry_run: bool,
    console: Console,
) -> tuple[Project | None, bool, bool]:
    """Validate --project read-only before confirmation.

    Returns:
        (project, create_project_pending, cancelled)
    """
    with console.status(f'[accent]Checking project "{rich_escape(project_name)}"...[/accent]'):
        proj = api.projects.get_by_name(project_name)
        if proj is None:
            try:
                proj = api.projects.get_by_id(project_name)
            except Exception:
                proj = None

        if proj is not None:
            return proj, False, False

        project_names: list[str] = []
        try:
            available_projects = api.projects.get_all()
            project_names = [p.name for p in available_projects]
        except Exception as e:
            _LOGGER.debug(f"Could not list available projects: {e}")

    close_matches = difflib.get_close_matches(project_name, project_names, n=3, cutoff=0.5)

    detail_lines = [f'Project "{project_name}" not found.']
    if close_matches:
        detail_lines.append("Did you mean: " + ", ".join(f'"{m}"' for m in close_matches) + "?")
    elif project_names:
        listed = ", ".join(f'"{n}"' for n in project_names[:_MAX_PROJECTS_LISTED])
        if len(project_names) > _MAX_PROJECTS_LISTED:
            listed += f", ... (+{len(project_names) - _MAX_PROJECTS_LISTED} more)"
        detail_lines.append(f"Available projects: {listed}")
    else:
        detail_lines.append("No existing projects were found in your workspace.")

    full_msg = "\n".join(detail_lines)

    if allow_interactive_create:
        console.print(f"[warning]{rich_escape(full_msg)}[/warning]")
        try:
            should_create = Confirm.ask(
                f'Create new project "{rich_escape(project_name)}"?',
                default=False,
                console=console,
            )
        except EOFError:
            should_create = False

        if should_create:
            return None, True, False
        return None, False, True

    hint = (
        "Run interactively without --dry-run to create it, or pass an existing project name."
        if dry_run
        else "Create the project first or run interactively (without --yes) to create it during upload."
    )
    raise DatamintUploadCliError(full_msg, hint=hint)


def _preflight_validate(
    api: Api,
    args: argparse.Namespace,
    *,
    has_segmentations: bool,
    has_dicom: bool,
    is_tty: bool,
    console: Console,
) -> _UploadPlan | None:
    """Perform read-only server validation before showing the upload summary.

    Returns None if the user interactively declined project creation (cancelling the run).
    """
    plan = _UploadPlan(
        has_dicom=has_dicom,
        anonymize=(not args.retain_pii) and has_dicom,
    )

    if args.project is not None:
        allow_create = is_tty and not args.yes and not args.dry_run
        proj, create_pending, cancelled = _resolve_project_preflight(
            api,
            args.project,
            allow_interactive_create=allow_create,
            dry_run=args.dry_run,
            console=console,
        )
        if cancelled:
            return None
        plan.project = proj
        plan.create_project_pending = create_pending

        if has_segmentations or args.worklist is not None:
            if proj is not None:
                with console.status("[accent]Validating worklist...[/accent]"):
                    try:
                        worklist_id, worklist_name = api.resources._find_upload_worklist(proj, args.worklist)
                    except ItemNotFoundError as e:
                        raise DatamintUploadCliError(
                            f'Worklist "{args.worklist}" was not found in project "{proj.name}".',
                            hint="Pass an existing worklist name/ID, or a new worklist name to create one.",
                        ) from e
                plan.worklist_name = worklist_name
                plan.worklist_exists = worklist_id is not None
            else:
                requested_wl = args.worklist or configs.DEFAULT_UPLOAD_WORKLIST_NAME
                if args.worklist is not None and _UUID_PATTERN.match(args.worklist):
                    raise DatamintUploadCliError(
                        f'Worklist ID "{args.worklist}" cannot exist in a new project "{args.project}".',
                        hint="Pass a worklist name (instead of a UUID) when creating a new project.",
                    )
                plan.worklist_name = requested_wl
                plan.worklist_exists = False

    if args.ai_model is not None and has_segmentations:
        plan.ai_model_name = args.ai_model
        with console.status(f'[accent]Checking AI model "{rich_escape(args.ai_model)}"...[/accent]'):
            plan.ai_model_exists = api.models.get_by_name(args.ai_model) is not None

    return plan


def print_input_summary(
    files_path: list[str],
    args: argparse.Namespace,
    segfiles: list[dict | None] | None,
    metadata_files: list[str | None] | None = None,
    include_extensions: list[str] | None = None,
    *,
    plan: _UploadPlan | None = None,
    stats: FileDiscoveryStats | None = None,
    console: Console | None = None,
) -> None:
    """Render a structured Rich pre-upload summary panel."""
    cons = console or _get_console()

    total_files = len(files_path)
    total_size = sum(os.path.getsize(file) for file in files_path)

    ext_dict: dict[str, int] = defaultdict(int)
    for file in files_path:
        ext_dict[_get_file_extension(file)] += 1
    ext_counts = sorted(ext_dict.items(), key=lambda x: x[1], reverse=True)

    distinguishing_paths = _get_minimal_distinguishing_paths(files_path)

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style='key', justify='right', no_wrap=True)
    grid.add_column()

    # Source
    source_str = str(args.path)
    if getattr(args, 'recursive', None) is not None:
        depth_desc = "unlimited" if args.recursive < 0 else f"depth {args.recursive}"
        source_str += f" (recursive: {depth_desc})"
    grid.add_row("Source", Text(source_str))

    # Files + sample preview
    files_text = Text(f"{total_files} file(s) ({naturalsize(total_size)})")
    grid.add_row("Files", files_text)

    if total_files == 1:
        sample_str = distinguishing_paths[files_path[0]]
    elif total_files == 2:
        sample_str = f"{distinguishing_paths[files_path[0]]}, {distinguishing_paths[files_path[1]]}"
    else:
        sample_str = (
            f"{distinguishing_paths[files_path[0]]}, ..., {distinguishing_paths[files_path[-1]]}"
        )
    grid.add_row("Preview", Text(sample_str, style='dim'))

    # Extensions
    ext_parts = [f"{ext or 'no extension'}: {count}" for ext, count in ext_counts]
    grid.add_row("File types", Text(", ".join(ext_parts)))

    # Filtered/skipped summary (only when relevant)
    if stats is not None and stats.total_filtered_files > 0:
        skip_bits: list[str] = []
        if stats.dicom_reports_excluded:
            skip_bits.append(f"{stats.dicom_reports_excluded} DICOM report(s)")
        default_excl_total = sum(stats.default_excluded_counts.values())
        if default_excl_total:
            skip_bits.append(f"{default_excl_total} default-excluded")
        user_excl_total = sum(stats.user_excluded_counts.values())
        if user_excl_total:
            skip_bits.append(f"{user_excl_total} extension-filtered")
        if stats.empty_files_skipped:
            skip_bits.append(f"{stats.empty_files_skipped} empty")
        if stats.system_files_skipped:
            skip_bits.append(f"{stats.system_files_skipped} system")
        if stats.broken_symlinks_skipped:
            skip_bits.append(f"{stats.broken_symlinks_skipped} broken symlink(s)")
        grid.add_row("Skipped", Text(", ".join(skip_bits), style='dim'))

    # Destination
    if args.project is not None:
        if plan is not None and plan.create_project_pending:
            proj_label = Text.assemble((args.project, "bold"), (" (will be created)", "warning"))
        elif plan is not None and plan.project is not None:
            proj_label = Text(plan.project.name, style="bold")
        else:
            proj_label = Text(args.project, style="bold")
        grid.add_row("Project", proj_label)
    else:
        status_str = "Published (no project)" if args.publish else "Inbox (no project)"
        grid.add_row("Destination", Text(status_str))

    if args.channel:
        grid.add_row("Channel", Text(args.channel))
    if args.tag:
        grid.add_row("Tags", Text(", ".join(args.tag)))
    if args.project is not None:
        grid.add_row("Status", Text("Published (implied by --project)"))

    # DICOM options
    has_dicom = plan.has_dicom if plan is not None else False
    if has_dicom or args.retain_pii or args.retain_attribute or not args.assemble_dicoms:
        if args.retain_pii:
            anon_text = Text("Disabled (--retain-pii)", style="warning")
        elif has_dicom:
            if args.retain_attribute:
                tags_str = ", ".join(f"({g:04X},{e:04X})" for g, e in args.retain_attribute)
                anon_text = Text(f"Enabled (retaining {tags_str})")
            else:
                anon_text = Text("Enabled")
        else:
            anon_text = Text("Not applicable (no DICOM files detected)", style="dim")
        grid.add_row("Anonymize DICOM", anon_text)

        if has_dicom or not args.assemble_dicoms:
            assemble_str = "Enabled" if args.assemble_dicoms else "Disabled (--no-assemble-dicoms)"
            grid.add_row("Assemble DICOMs", Text(assemble_str))

    # JSON Metadata
    if metadata_files is not None:
        num_metadata_files = sum(1 for m in metadata_files if m is not None)
        if num_metadata_files > 0:
            grid.add_row(
                "JSON metadata",
                Text(f"{num_metadata_files} / {total_files} ({num_metadata_files / total_files:.0%})"),
            )

    # Segmentations
    warnings_to_show: list[str] = []
    if len(ext_counts) > 1 and include_extensions is None:
        warnings_to_show.append(
            "Multiple file extensions detected. Verify the list above or pass --include-extensions."
        )

    if segfiles is not None:
        num_segfiles = sum(1 for seg in segfiles if seg is not None)
        seg_text = f"{num_segfiles} / {total_files} ({num_segfiles / total_files:.0%})"
        seg_style = "warning" if num_segfiles == 0 else ""
        grid.add_row("Segmentations", Text(seg_text, style=seg_style))
        if num_segfiles == 0:
            warnings_to_show.append(
                f"No segmentation files matched under '{args.segmentation_path}'."
            )

        if args.segmentation_names is not None and num_segfiles > 0:
            segnames_count = sum(1 for seg in segfiles if seg is not None and 'names' in seg)
            names_text = f"{segnames_count} / {num_segfiles} ({segnames_count / num_segfiles:.0%})"
            names_style = "warning" if segnames_count == 0 else ""
            grid.add_row("Named segs", Text(names_text, style=names_style))
            if segnames_count == 0:
                warnings_to_show.append(
                    "No segmentation files matched names from --segmentation-names."
                )

    # Worklist
    has_segmentations = segfiles is not None and any(seg is not None for seg in segfiles)
    if args.project is not None and (has_segmentations or args.worklist is not None):
        wl_name = (plan.worklist_name if plan and plan.worklist_name else None) or (
            args.worklist or configs.DEFAULT_UPLOAD_WORKLIST_NAME
        )
        if plan is not None and plan.worklist_exists is True:
            wl_label = Text(f'"{wl_name}" (existing)')
        elif plan is not None and plan.worklist_exists is False:
            wl_label = Text.assemble((f'"{wl_name}"', ""), (" (will be created)", "accent"))
        else:
            wl_label = Text(f'"{wl_name}" (created if not found)')
        grid.add_row("Worklist", wl_label)

    # AI model
    if plan is not None and plan.ai_model_name is not None:
        suffix = "existing" if plan.ai_model_exists else "will be created"
        grid.add_row(
            "AI model",
            Text(f'"{plan.ai_model_name}" ({suffix}; annotator mode: {args.ai_segmentations})'),
        )

    title = "Upload Summary (Dry Run)" if getattr(args, 'dry_run', False) else "Upload Summary"
    border = "accent" if getattr(args, 'dry_run', False) else "cyan"
    cons.print(Panel(grid, title=f"[title]{title}[/title]", border_style=border, expand=False))

    for warn_msg in warnings_to_show:
        _USER_LOGGER.warning(warn_msg)


def print_results_summary(
    files_path: list[str],
    results: list[str | Exception],
    *,
    project: Project | None = None,
    elapsed_seconds: float | None = None,
    log_file: str | None = None,
    console: Console | None = None,
) -> int:
    """Render a Rich post-upload summary and grouped failure breakdown.

    Returns:
        Number of failed uploads.
    """
    cons = console or _get_console()

    total_files = len(results)
    failure_count = sum(1 for r in results if isinstance(r, Exception))
    success_count = total_files - failure_count
    distinguishing_paths = _get_minimal_distinguishing_paths(files_path)

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style='key', justify='right', no_wrap=True)
    grid.add_column()
    grid.add_row("Total files", str(total_files))
    grid.add_row("Succeeded", Text(str(success_count), style='success' if success_count > 0 else 'dim'))
    if failure_count > 0:
        grid.add_row("Failed", Text(str(failure_count), style='error'))
    if elapsed_seconds is not None:
        grid.add_row("Elapsed", _format_elapsed(elapsed_seconds))
    if project is not None and success_count > 0:
        try:
            proj_url = project.url
        except Exception:
            proj_url = None
        if proj_url:
            grid.add_row("Project URL", Text(proj_url, style='accent'))

    if failure_count == 0:
        title = "[success]✅ Upload Complete[/success]"
        border_style = "green"
    elif success_count == 0:
        title = "[error]❌ Upload Failed[/error]"
        border_style = "red"
    else:
        title = "[warning]⚠️ Upload Completed with Errors[/warning]"
        border_style = "yellow"

    cons.print(Panel(grid, title=title, border_style=border_style, expand=False))

    if failure_count > 0:
        groups = _group_upload_failures(files_path, results, distinguishing_paths)
        cons.print(f"[warning]Failure breakdown ({len(groups)} distinct error(s)):[/warning]")
        for group in groups:
            g_files: list[str] = group['files']
            count = len(g_files)
            cat = rich_escape(group['category'])
            reason = rich_escape(group['reason'])
            cons.print(f"  [error]• {cat}[/error] ({count} file{'s' if count != 1 else ''}): {reason}")
            shown = g_files[:_MAX_SAMPLES_PER_ERROR_GROUP]
            for fp in shown:
                cons.print(f"      - {rich_escape(fp)}", style='dim')
            remaining = count - len(shown)
            if remaining > 0:
                cons.print(f"      ... and {remaining} more file(s)", style='dim')
            if group['hint']:
                cons.print(f"      [accent]Hint:[/accent] {rich_escape(group['hint'])}")

        active_log = log_file if log_file is not None else get_active_log_file()
        if active_log:
            cons.print(f"[dim]Full error details were written to: {rich_escape(active_log)}[/dim]")
        cons.print("[dim]Re-run with --verbose for full tracebacks.[/dim]")

    return failure_count


def _print_cli_error(message: str, hint: str | None = None, *, console: Console | None = None) -> None:
    cons = console or _get_console()
    cons.print(f"[error]❌ {rich_escape(message)}[/error]")
    if hint:
        cons.print(f"[accent]Hint:[/accent] {rich_escape(hint)}")


def main() -> None:
    global CONSOLE
    load_cmdline_logging_config()
    CONSOLE = _get_console()

    args = _parse_args()
    _configure_logging(args.verbose)

    api: Api | None = None
    try:
        # 1. Local file discovery & filtering
        default_excluded_applied = (
            DEFAULT_EXCLUDED_EXTENSIONS
            if args.include_extensions is None and not args.no_default_exclusions
            else None
        )
        effective_exclude_extensions = args.exclude_extensions
        if default_excluded_applied is not None:
            user_excludes = args.exclude_extensions or []
            effective_exclude_extensions = list(set(DEFAULT_EXCLUDED_EXTENSIONS) | set(user_excludes))
            _LOGGER.debug(f"Applied default excluded extensions: {effective_exclude_extensions}")

        stats = FileDiscoveryStats()
        with CONSOLE.status("[accent]Scanning files...[/accent]"):
            if os.path.isfile(args.path):
                files_path = [str(Path(args.path).resolve())]
                if args.recursive is not None:
                    _USER_LOGGER.warning("Recursive flag ignored because the specified path is a file.")
            else:
                files_path = _get_files_from_path(
                    path=args.path,
                    recursive_depth=args.recursive,
                    exclude_pattern=args.exclude,
                    include_extensions=args.include_extensions,
                    exclude_extensions=effective_exclude_extensions,
                    stats=stats,
                    default_excluded_extensions=default_excluded_applied,
                )

            if len(files_path) == 0:
                raise _build_no_files_error(args.path, args, stats)

            metadata_files, files_path = _collect_metadata_files(files_path, args.auto_detect_json)
            if len(files_path) == 0:
                raise DatamintUploadCliError(
                    f"Only JSON metadata files were found in '{args.path}'.",
                    hint="Pass --no-auto-detect-json if you intend to upload JSON files directly.",
                )

            segmentation_names = (
                _read_segmentation_names(args.segmentation_names)
                if args.segmentation_names is not None
                else None
            )

            _LOGGER.debug(f'Finding segmentations at {args.segmentation_path}')
            if args.segmentation_path is None:
                if args.ai_model is not None:
                    _USER_LOGGER.warning(
                        "AI model specified without --segmentation-path. Ignoring AI model association."
                    )
                segfiles = None
            else:
                segfiles = _find_segmentation_files(
                    args.segmentation_path,
                    files_path,
                    segmentation_metainfo=segmentation_names,
                )
                if args.project is None:
                    _USER_LOGGER.warning(
                        "Segmentations uploaded without --project are not linked to any project worklist, "
                        "so they won't count as annotated in any project."
                    )

        with CONSOLE.status("[accent]Inspecting files...[/accent]"):
            files_path, metadata_files, segfiles, has_dicom = _inspect_dicom_files(
                files_path, metadata_files, segfiles, stats
            )

        if len(files_path) == 0:
            raise DatamintUploadCliError(
                f"All discovered DICOM files in '{args.path}' were DICOM Structured Reports (SR), "
                "which are not uploaded as imaging resources."
            )

        has_segmentations = segfiles is not None and any(seg is not None for seg in segfiles)

        # 2. Authenticate & connect (online pre-flight runs for --dry-run too)
        api_key = handle_api_key()
        if api_key is None:
            raise DatamintUploadCliError(
                "API key not found.",
                hint="Run 'datamint config' or set the DATAMINT_API_KEY environment variable.",
            )
        os.environ[configs.ENV_VARS[configs.APIKEY_KEY]] = api_key

        with CONSOLE.status("[accent]Connecting to Datamint...[/accent]"):
            api = Api(check_connection=True)

        # 3. Read-only server pre-flight validation
        is_tty = _is_interactive_stdin()
        plan = _preflight_validate(
            api,
            args,
            has_segmentations=has_segmentations,
            has_dicom=has_dicom,
            is_tty=is_tty,
            console=CONSOLE,
        )
        if plan is None:
            _USER_LOGGER.info("Upload cancelled.")
            return

        # 4. Pre-upload summary
        print_input_summary(
            files_path,
            args=args,
            segfiles=segfiles,
            metadata_files=metadata_files,
            include_extensions=args.include_extensions,
            plan=plan,
            stats=stats,
            console=CONSOLE,
        )

        # 5. Dry-run exit or confirmation
        if args.dry_run:
            CONSOLE.print("[success]✓ Dry run complete. Pre-flight checks passed; nothing was uploaded.[/success]")
            return

        if not args.yes:
            if is_tty:
                try:
                    proceed = Confirm.ask("Proceed with upload?", default=True, console=CONSOLE)
                except EOFError:
                    proceed = False
                if not proceed:
                    _USER_LOGGER.info("Upload cancelled.")
                    return
            else:
                _USER_LOGGER.info("Non-interactive terminal detected; proceeding without confirmation.")

        # 6. Deferred server-side preparations (only after confirmation)
        project = plan.project
        if plan.create_project_pending and args.project is not None:
            with CONSOLE.status(f'[accent]Creating project "{rich_escape(args.project)}"...[/accent]'):
                project = api.projects.create(
                    name=args.project,
                    description="Created via 'datamint upload'.",
                    exists_ok=True,
                )
            CONSOLE.print(f'[success]✅ Created project "{rich_escape(project.name)}".[/success]')

        if plan.ai_model_name is not None and not plan.ai_model_exists:
            with CONSOLE.status(f'[accent]Creating AI model "{rich_escape(plan.ai_model_name)}"...[/accent]'):
                api.models.create(plan.ai_model_name, exists_ok=True)
            CONSOLE.print(f'[success]✅ Created AI model "{rich_escape(plan.ai_model_name)}".[/success]')

        # 7. Upload resources
        on_error_mode = 'raise' if args.on_error == 'stop' else 'skip'
        started = time.monotonic()
        with _suppress_sdk_console_logs(args.verbose):
            results = list(
                api.resources.upload_resources(
                    channel=args.channel,
                    files_path=files_path,
                    tags=args.tag,
                    on_error=on_error_mode,
                    anonymize=plan.anonymize,
                    anonymize_retain_codes=args.retain_attribute,
                    mung_filename=args.mungfilename,
                    publish=args.publish,
                    publish_to=project if project is not None else args.project,
                    segmentation_files=segfiles,
                    transpose_segmentation=args.transpose_segmentation,
                    model_name=plan.ai_model_name,
                    assemble_dicoms=args.assemble_dicoms,
                    metadata=metadata_files,
                    discard_dicom_reports=False,
                    progress_bar=True,
                    worklist=args.worklist,
                    ai_segmentations=args.ai_segmentations,
                )
            )
        elapsed = time.monotonic() - started

        _LOGGER.debug(f"Number of results: {len(results)}")

        num_failures = print_results_summary(
            files_path,
            results,
            project=project,
            elapsed_seconds=elapsed,
            console=CONSOLE,
        )
        if num_failures > 0:
            sys.exit(1)

    except KeyboardInterrupt:
        CONSOLE.print(
            "\nUpload cancelled by user. Any files already uploaded remain on the server.",
            style='warning',
        )
        sys.exit(1)
    except Exception as e:
        if args.verbose:
            _LOGGER.exception(e)
        api_url = configs.get_value(configs.APIURL_KEY)
        msg, hint = _format_exception_for_user(e, api_url=api_url)
        _print_cli_error(msg, hint=hint, console=CONSOLE)
        active_log = get_active_log_file()
        if active_log and not isinstance(e, DatamintUploadCliError):
            CONSOLE.print(f"[dim]Log file: {rich_escape(active_log)}[/dim]")
        if not args.verbose and not isinstance(e, DatamintUploadCliError):
            CONSOLE.print("[dim]Re-run with --verbose for the full traceback.[/dim]")
        sys.exit(1)
    finally:
        if api is not None:
            with contextlib.suppress(Exception):
                api.close()


if __name__ == '__main__':
    main()
