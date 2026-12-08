"""
Test module for upload functionality validation.
"""
import logging
import os
import tempfile
from pathlib import Path

_LOGGER = logging.getLogger(__name__)


class TestUploadValidation:
    """Test suite for upload validation and error handling."""

    def test_segmentation_file_discovery(self) -> None:
        """Test segmentation file discovery algorithms."""
        from datamint.client_cmd_tools.datamint_upload import _find_segmentation_files
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create directory structure
            seg_dir = os.path.join(tmpdir, "segmentations")
            os.makedirs(seg_dir)
            
            # Create test files
            seg_file = os.path.join(seg_dir, "seg.nii.gz")
            Path(seg_file).touch()
            
            image_file = os.path.join(tmpdir, "image.dcm")
            Path(image_file).touch()
            
            # Test segmentation discovery
            seg_files = _find_segmentation_files(seg_dir, [image_file])
            assert seg_files is not None

    def test_file_extension_filtering(self) -> None:
        """Test file extension filtering functionality."""
        from datamint.client_cmd_tools.datamint_upload import filter_files
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files with different extensions
            files = [
                Path(tmpdir) / "test.dcm",
                Path(tmpdir) / "test.png",
                Path(tmpdir) / "test.txt",
                Path(tmpdir) / "test.json",
            ]
            
            for f in files:
                f.touch()
                # Add some content to avoid size filtering
                f.write_bytes(b"test content")
            
            # Test include filtering
            filtered = filter_files(files, include_extensions=['dcm', 'png'])
            filtered_names = [f.suffix for f in filtered]
            assert '.dcm' in filtered_names
            assert '.png' in filtered_names
            assert '.txt' not in filtered_names
            
            # Test exclude filtering
            filtered = filter_files(files, exclude_extensions=['txt', 'json'])
            filtered_names = [f.suffix for f in filtered]
            assert '.dcm' in filtered_names
            assert '.png' in filtered_names
            assert '.txt' not in filtered_names
            assert '.json' not in filtered_names

    def test_system_file_filtering(self) -> None:
        """Test that system files are properly filtered out."""
        from datamint.client_cmd_tools.datamint_upload import _is_system_file
        
        # Test system files
        assert _is_system_file(Path(".DS_Store"))
        assert _is_system_file(Path("Thumbs.db"))
        assert _is_system_file(Path("__pycache__/test.pyc"))
        assert _is_system_file(Path("project/__MACOSX/file.txt"))
        
        # Test normal files
        assert not _is_system_file(Path("data.dcm"))
        assert not _is_system_file(Path("image.png"))

    def test_extension_filtering_compound_and_case_insensitive(self, tmp_path: Path) -> None:
        """Compound extensions (.nii.gz), uppercase extensions, and comma lists work consistently."""
        from datamint.client_cmd_tools.datamint_upload import _get_file_extension, filter_files

        nifti_gz = tmp_path / "brain.nii.gz"
        dicom_upper = tmp_path / "SLICE.DCM"
        png_file = tmp_path / "preview.png"
        txt_file = tmp_path / "notes.txt"
        for f in (nifti_gz, dicom_upper, png_file, txt_file):
            f.write_bytes(b"payload-bytes")

        assert _get_file_extension(nifti_gz) == ".nii.gz"
        assert _get_file_extension(dicom_upper) == ".dcm"

        # Compound extension matching without leading dot
        only_nifti = filter_files([nifti_gz, dicom_upper, png_file], include_extensions=["nii.gz"])
        assert only_nifti == [nifti_gz]

        # Case-insensitive & comma-separated with whitespace
        dicom_and_png = filter_files(
            [nifti_gz, dicom_upper, png_file, txt_file],
            include_extensions=["dcm, png"],
        )
        assert set(dicom_and_png) == {dicom_upper, png_file}

        # Exclude compound extension specifically
        without_nifti = filter_files(
            [nifti_gz, dicom_upper, txt_file],
            exclude_extensions=[".nii.gz", "TXT"],
        )
        assert without_nifti == [dicom_upper]

    def test_file_discovery_diagnostics(self, tmp_path: Path) -> None:
        """Discovery stats yield actionable messages when no uploadable files remain."""
        from datamint.client_cmd_tools.datamint_upload import (
            DEFAULT_EXCLUDED_EXTENSIONS,
            FileDiscoveryStats,
            _build_no_files_error,
            _get_files_from_path,
            _parse_args,
        )

        # Case 1: Only subdirectories present without -r
        nested_dir = tmp_path / "nested_only"
        (nested_dir / "patient_01").mkdir(parents=True)
        (nested_dir / "patient_01" / "scan.dcm").write_bytes(b"dicom-data")

        args = _parse_args([str(nested_dir)])
        stats = FileDiscoveryStats()
        found = _get_files_from_path(nested_dir, recursive_depth=args.recursive, stats=stats)
        assert found == []
        assert stats.subdirs_skipped == 1
        err = _build_no_files_error(str(nested_dir), args, stats)
        assert "subdirectory" in err.message.lower()
        assert err.hint is not None and "-r" in err.hint

        # Case 2: Only default-excluded files
        docs_dir = tmp_path / "docs_only"
        docs_dir.mkdir()
        (docs_dir / "readme.txt").write_bytes(b"some text")
        (docs_dir / "meta.json").write_bytes(b'{"a": 1}')

        args_docs = _parse_args([str(docs_dir)])
        stats_docs = FileDiscoveryStats()
        found_docs = _get_files_from_path(
            docs_dir,
            exclude_extensions=DEFAULT_EXCLUDED_EXTENSIONS,
            stats=stats_docs,
            default_excluded_extensions=DEFAULT_EXCLUDED_EXTENSIONS,
        )
        assert found_docs == []
        err_docs = _build_no_files_error(str(docs_dir), args_docs, stats_docs)
        assert "default" in err_docs.message.lower()
        assert err_docs.hint is not None and "--no-default-exclusions" in err_docs.hint

        # Case 3: Only empty files (< 4 bytes)
        empty_dir = tmp_path / "empty_files"
        empty_dir.mkdir()
        (empty_dir / "a.dcm").write_bytes(b"ab")

        args_empty = _parse_args([str(empty_dir)])
        stats_empty = FileDiscoveryStats()
        found_empty = _get_files_from_path(empty_dir, stats=stats_empty)
        assert found_empty == []
        err_empty = _build_no_files_error(str(empty_dir), args_empty, stats_empty)
        assert "empty" in err_empty.message.lower()

    def test_parse_args_validation_and_aliases(self, tmp_path: Path) -> None:
        """Conflicting flags exit with argparse error (code 2) and new aliases parse properly."""
        import pytest

        from datamint.client_cmd_tools.datamint_upload import _parse_args

        img = tmp_path / "img.png"
        img.write_bytes(b"png-bytes")
        seg = tmp_path / "seg.png"
        seg.write_bytes(b"seg-bytes")
        names_yaml = tmp_path / "names.yaml"
        names_yaml.write_text("class_names:\n  1: liver\n", encoding="utf-8")

        parsed = _parse_args([
            str(img),
            "-y",
            "--dry-run",
            "--on-error", "stop",
            "--segmentation-path", str(seg),
            "--segmentation-names", str(names_yaml),
        ])
        assert parsed.yes is True
        assert parsed.dry_run is True
        assert parsed.on_error == "stop"
        assert parsed.segmentation_path == str(seg)
        assert parsed.segmentation_names == str(names_yaml)

        # Conflicting combinations must fail via parser.error (SystemExit(2))
        invalid_argvs = [
            [str(img), "--path", str(img)],
            [str(img), "--retain-pii", "--retain-attribute", "(0008,0050)"],
            [str(img), "--include-extensions", "png", "--exclude-extensions", "txt"],
            [str(img), "--worklist", "WL1"],
        ]
        for argv in invalid_argvs:
            with pytest.raises(SystemExit) as exc_info:
                _parse_args(argv)
            assert exc_info.value.code == 2

    def test_group_upload_failures(self) -> None:
        """Identical errors across many files collapse into a single group with accurate counts."""
        from datamint.client_cmd_tools.datamint_upload import (
            _get_minimal_distinguishing_paths,
            _group_upload_failures,
        )
        from datamint.exceptions import AuthenticationError, ServerError

        files = [f"/data/study_{i}/scan.dcm" for i in range(4)]
        results: list[str | Exception] = [
            "res-0",
            ServerError("Internal Server Error", status_code=500),
            ServerError("Internal Server Error", status_code=500),
            AuthenticationError("Invalid API key"),
        ]
        dist = _get_minimal_distinguishing_paths(files)
        groups = _group_upload_failures(files, results, dist)

        assert len(groups) == 2
        assert groups[0]["category"] == "Server error"
        assert len(groups[0]["files"]) == 2
        assert groups[1]["category"] == "Authentication error"
        assert len(groups[1]["files"]) == 1
        assert groups[1]["hint"] and "datamint config" in groups[1]["hint"]

    def test_preflight_missing_project_suggestions_and_deferred_create(self) -> None:
        """Missing --project suggests close matches and never mutates server during preflight."""
        from types import SimpleNamespace

        import pytest
        from rich.console import Console

        from datamint.client_cmd_tools.datamint_upload import (
            DatamintUploadCliError,
            _preflight_validate,
        )

        created_projects: list[str] = []

        class _FakeProjectsApi:
            def get_by_name(self, _name: str):
                return None

            def get_by_id(self, _pid: str):
                return None

            def get_all(self):
                return [
                    SimpleNamespace(name="LungCT_2026"),
                    SimpleNamespace(name="BrainMRI"),
                ]

            def create(self, name: str, **_kwargs):
                created_projects.append(name)
                return SimpleNamespace(name=name, id="p-new", url="https://app.datamint.io/p-new")

        fake_api = SimpleNamespace(projects=_FakeProjectsApi(), resources=SimpleNamespace(), models=SimpleNamespace())
        console = Console(file=open(os.devnull, "w"), force_terminal=False)
        try:
            # Non-interactive / dry-run fails fast with close-match suggestion
            args_dry = SimpleNamespace(
                project="LungCT_2025",
                worklist=None,
                ai_model=None,
                retain_pii=False,
                yes=False,
                dry_run=True,
            )
            with pytest.raises(DatamintUploadCliError) as exc_info:
                _preflight_validate(
                    fake_api,
                    args_dry,
                    has_segmentations=False,
                    has_dicom=False,
                    is_tty=True,
                    console=console,
                )
            assert "LungCT_2026" in exc_info.value.message
            assert created_projects == []
        finally:
            console.file.close()

    def test_main_dry_run_and_error_exit_codes(self, tmp_path: Path, monkeypatch) -> None:
        """main() exits 0 on valid --dry-run (no upload/mutation) and exits 1 on connection/upload failures."""
        from types import SimpleNamespace

        import pytest

        from datamint.client_cmd_tools import datamint_upload
        from datamint.exceptions import NetworkError

        img = tmp_path / "sample.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n12345678")

        monkeypatch.setattr(datamint_upload, "load_cmdline_logging_config", lambda: None)
        monkeypatch.setattr(datamint_upload, "handle_api_key", lambda: "test-api-key")
        monkeypatch.setattr(datamint_upload, "_is_interactive_stdin", lambda: False)

        # 1) Connection failure must exit with code 1 (previously returned 0)
        def _fail_api(**_kwargs):
            raise NetworkError("connection refused")

        monkeypatch.setattr(datamint_upload, "Api", _fail_api)
        monkeypatch.setattr("sys.argv", ["datamint upload", str(img)])
        with pytest.raises(SystemExit) as exc_info:
            datamint_upload.main()
        assert exc_info.value.code == 1

        # 2) Online --dry-run validates project read-only and never calls upload_resources or create()
        upload_called = False
        model_created = False
        proj_obj = SimpleNamespace(name="DemoProj", id="proj-1", url="https://app.datamint.io/projects/proj-1")

        class _FakeApi:
            def __init__(self, **_kwargs):
                self.projects = SimpleNamespace(
                    get_by_name=lambda name: proj_obj if name == "DemoProj" else None,
                    get_by_id=lambda _pid: None,
                    get_all=lambda: [proj_obj],
                )
                self.models = SimpleNamespace(
                    get_by_name=lambda _name: None,
                    create=self._create_model,
                )
                self.resources = SimpleNamespace(
                    upload_resources=self._upload,
                    _find_upload_worklist=lambda _proj, wl: (None, wl or "Imported annotations"),
                )

            def _create_model(self, *_args, **_kwargs):
                nonlocal model_created
                model_created = True

            def _upload(self, **_kwargs):
                nonlocal upload_called
                upload_called = True
                return ["res-1"]

            def close(self):
                pass

        monkeypatch.setattr(datamint_upload, "Api", _FakeApi)
        monkeypatch.setattr("sys.argv", ["datamint upload", str(img), "--project", "DemoProj", "--dry-run"])
        datamint_upload.main()
        assert upload_called is False
        assert model_created is False

    def test_main_deferred_project_create_and_partial_failure_exit_code(self, tmp_path: Path, monkeypatch) -> None:
        """Deferred project creation does not fire if final confirmation is declined; partial failures exit 1."""
        from types import SimpleNamespace

        import pytest

        from datamint.client_cmd_tools import datamint_upload
        from datamint.exceptions import ServerError

        img1 = tmp_path / "a.png"
        img2 = tmp_path / "b.png"
        img1.write_bytes(b"\x89PNG\r\n\x1a\n1111")
        img2.write_bytes(b"\x89PNG\r\n\x1a\n2222")

        monkeypatch.setattr(datamint_upload, "load_cmdline_logging_config", lambda: None)
        monkeypatch.setattr(datamint_upload, "handle_api_key", lambda: "test-api-key")

        created_projects: list[str] = []
        proj_obj = SimpleNamespace(name="NewProj", id="proj-new", url="https://app.datamint.io/projects/proj-new")

        class _FakeApi:
            def __init__(self, **_kwargs):
                self.projects = SimpleNamespace(
                    get_by_name=lambda _name: None,
                    get_by_id=lambda _pid: None,
                    get_all=lambda: [],
                    create=self._create_project,
                )
                self.models = SimpleNamespace(get_by_name=lambda _name: None, create=lambda *_a, **_kw: None)
                self.resources = SimpleNamespace(
                    upload_resources=self._upload,
                    _find_upload_worklist=lambda _proj, wl: (None, wl or "Imported annotations"),
                )

            def _create_project(self, name: str, **_kwargs):
                created_projects.append(name)
                return proj_obj

            def _upload(self, **_kwargs):
                return ["res-1", ServerError("Boom", status_code=500)]

            def close(self):
                pass

        monkeypatch.setattr(datamint_upload, "Api", _FakeApi)

        # 1) Interactive: user confirms creating project, then declines final upload confirmation -> zero mutations
        answers = iter([True, False])
        monkeypatch.setattr(datamint_upload, "_is_interactive_stdin", lambda: True)
        monkeypatch.setattr(datamint_upload.Confirm, "ask", lambda *_a, **_kw: next(answers))
        monkeypatch.setattr("sys.argv", ["datamint upload", str(tmp_path), "--project", "NewProj"])
        datamint_upload.main()
        assert created_projects == []

        # 2) Interactive: user confirms both -> project created once, partial upload failure exits with code 1
        answers_confirm = iter([True, True])
        monkeypatch.setattr(datamint_upload.Confirm, "ask", lambda *_a, **_kw: next(answers_confirm))
        with pytest.raises(SystemExit) as exc_info:
            datamint_upload.main()
        assert exc_info.value.code == 1
        assert created_projects == ["NewProj"]

