.. _command_line_tools:

Command-line tools
==================

:bdg-success:`Beginner`

All Datamint command-line tools are invoked through a single ``datamint`` command, followed
by a subcommand and its arguments — the same ``tool <command> ARGS`` pattern used by tools
like ``docker``, ``git``, and ``pip``:

.. code-block:: bash

    datamint config --help

.. note::
   If the ``datamint config`` command does not work, try:

   .. code-block:: bash

       python -m datamint config

You should see this in the first line:

.. code-block:: bash

    usage: datamint config [-h] [--api-key API_KEY] [--default-url DEFAULT_URL] [-i] [...]

There are eight command-line tools available:

- ``datamint config``: To configure the Datamint API key and URL.
- ``datamint upload``: To upload DICOM, NIfTI, video, image, and segmentation files to the Datamint server.
- ``datamint import``: To import an already-labeled dataset (COCO, Pascal VOC, or YOLO) into a Datamint project.
- ``datamint download``: To download and cache a Datamint project's dataset locally.
- ``datamint init``: To scaffold a ready-to-run project (upload, train, and deploy scripts).
- ``datamint example``: To populate a project with a ready-made example dataset, no data of your own required.
- ``datamint train``: To train a model on a Datamint project using a built-in one-line trainer.
- ``datamint inference``: To run local inference with a registered Datamint model against a local file.

Configuring the Datamint settings
---------------------------------

The ``datamint config`` command-line tool is useful for configuring the Datamint API key and URL,
consequently avoiding the need to manually pass them as arguments or environment variables to the other commands later.

To manage Datamint configurations, just run

.. code-block:: bash

    datamint config

It starts an interactive prompt, guiding you through the configuration process.

To set the API key without the interactive prompt, use the command-line option ``--api-key``:

.. code-block:: bash

    datamint config --api-key YOUR_API_KEY

Local data management
+++++++++++++++++++++

The same CLI can also inspect and clean local Datamint data stored under ``~/.datamint``.
Active local data is grouped by cache namespace such as ``resources`` or ``annotations``
instead of individual cached resources, so cleanup happens at that higher level:

.. code-block:: bash

    datamint config --list-local-data            # List all local data namespaces
    datamint config --clean-local-data resources  # Clean resource cache
    datamint config --clean-local-data annotations # Clean annotation cache
    datamint config --clean-all-local-data       # Clean all local data

Uploading DICOMs/resources to Datamint server
---------------------------------------------

To upload DICOM files to the Datamint server, use the
``datamint upload`` command. For example, to upload all the DICOM files in the
``/path/to/dicom_files`` directory, run:

.. code-block:: bash

    datamint upload /path/to/dicom_files/

.. note::
   If the ``datamint upload`` command does not work, try:

   .. code-block:: bash

       python -m datamint upload

By default, the DICOM files are anonymized before uploading. If you want to
retain the personal identifiable information (PII) in the DICOM files, use the
``--retain-pii`` flag:

.. code-block:: bash

    datamint upload /path/to/dicom_files/ --retain-pii

To upload all DICOMs in a directory and also in its subdirectories,
you can use the recursive option ``-r`` flag:

.. code-block:: bash

    datamint upload /path/to/dicom_files/ -r

In Datamint, you can use channels to organize your DICOMs/resources.
In that case, use the ``--channel`` flag:

.. code-block:: bash

    datamint upload /path/to/video.mp4 --channel "CT scans"

To upload resources, associating them with a tag, run:

.. code-block:: bash

    datamint upload /path/to/dicom_files --tag "my_tag"

You can specify multiple tags by repeating the ``--tag`` flag:

.. code-block:: bash

    datamint upload /path/to/dicom_files --tag "tag1" --tag "tag2"

You can bypass the inbox/review and directly publish your resources with the ``--publish`` flag:

.. code-block:: bash

    datamint upload /path/to/resource_file --publish

Example using include and exclude extensions options:
+++++++++++++++++++++++++++++++++++++++++++++++++++++

To upload only DICOM files, run:

.. code-block:: bash

    datamint upload /root_dir --include-extensions dcm

To upload all files except the .txt and .csv files, run:

.. code-block:: bash

    datamint upload /root_dir --exclude-extensions txt csv

Uploading segmentations along with the resources
+++++++++++++++++++++++++++++++++++++++++++++++++

To upload segmentations along with the resources, you can use

.. code-block:: bash

    datamint upload data/OAI_CARE/dicoms/ -r --segmentation_path data/OAI_CARE/segmentations/ --publish

Both ``data/OAI_CARE/dicoms/`` and ``data/OAI_CARE/segmentations/`` must obey the same folder structure.
Both folders and files can have arbitrary names.

If you want to provide segmentation label names, use ``--segmentation_names`` with
either a YAML file or an ITK-SNAP label export CSV/TXT file. For YAML input, the
file can look like this:

.. code-block:: yaml

    segmentation_names: ["Bones", "BoneHead", "BML"]
    class_names: {
        1: "Femur",
        2: "Tibia",
        4: "FC",
        8: "TC",
        16: "PAT"
    }

Here, ``segmentation_names`` are matched from the segmentation filenames
(for instance, ``BoneHead`` in ``Case14_9587749__TSE_BoneHead_2.nii.gz``)
and ``class_names`` maps pixel values to class names.
``class_names`` is optional, so you can provide only ``segmentation_names`` if you do not want to map pixel values.
You can provide the segmentation names file with the ``--segmentation_names`` flag:

.. code-block:: bash

    datamint upload data/OAI_CARE/dicoms/ -r --segmentation_path data/OAI_CARE/segmentations/ --segmentation_names segmentation_names.yaml --publish

Associating uploaded segmentations with a deployed model
++++++++++++++++++++++++++++++++++++++++++++++++++++++++

If the uploaded segmentations were produced by a deployed Datamint model, use
``--ai-model`` to associate the created annotations with that model:

.. code-block:: bash

    datamint upload data/OAI_CARE/dicoms/ -r --segmentation_path data/OAI_CARE/segmentations/ --segmentation_names segmentation_names.yaml --ai-model knee-segmentation-v2 --publish

The value passed to ``--ai-model`` must match the name of an existing deployed
model on the server. This option only affects uploaded segmentations; resource
uploads without ``--segmentation_path`` are unchanged.

Linking segmentations to a project worklist
+++++++++++++++++++++++++++++++++++++++++++

Annotations count toward a project only through one of its worklists. 

When ``--project`` and ``--segmentation_path`` are given, the uploaded resources are added to the
worklist ``Imported annotations`` of the project (created if it does not exist yet) and the
segmentations are linked to it. Resources without a segmentation are added too, so they show up
as still to annotate. Use ``--worklist`` to pick another worklist, by name or id:

.. code-block:: bash

    datamint upload data/OAI_CARE/dicoms/ -r --segmentation_path data/OAI_CARE/segmentations/ --project MyProject --worklist "Knee worklist"

Segmentations uploaded with ``--ai-model`` are AI segmentations: annotators see them in the worklist
as a starting point they can edit and save as their own annotation (``--ai-segmentations viewable``
shows them read-only instead). AI segmentations alone don't make a file count as annotated: it
counts once an annotator saves an annotation in the worklist or marks it as done.
Give the segment names with ``--segmentation_names`` so the worklist knows which AI segmentations to show.
This only affects the worklist: the project's file viewer shows AI segmentations either way.

A worklist is set when the annotation is created, so segmentations uploaded before without a worklist
are not linked to it afterwards.

JSON metadata support for NIfTI files
+++++++++++++++++++++++++++++++++++++

When uploading NIfTI files (.nii or .nii.gz), the tool automatically detects and includes JSON metadata files with the same base name.
For example, if you have ``image.nii.gz``, it will automatically include ``image.json`` if it exists.

.. code-block:: bash

    datamint upload /path/to/nifti_files/ -r

This feature can be disabled with ``--no-auto-detect-json`` flag:

.. code-block:: bash

    datamint upload /path/to/nifti_files/ -r --no-auto-detect-json

Checking uploaded segmentations
+++++++++++++++++++++++++++++++

To check if the segmentations were uploaded correctly, you can see some information after running your command line:

.. code-block:: console

    (...)
    Number of images with an associated segmentation: 4 (100%)
    Number of segmentations with associated name: 4 (100%)
    Do you want to proceed with the upload? (y/n):

All available options
+++++++++++++++++++++

See all available options by running ``datamint upload --help``:

  -h, --help            show this help message and exit
  --path FILE           Path to the resource file(s) or a directory (alternative to positional argument)
  -r [RECURSIVE], --recursive [RECURSIVE]
                        Recurse folders looking for DICOMs. If a number is passed, recurse that number of levels.
  --exclude EXCLUDE     Exclude folders that match the specified pattern. Example: "*_not_to_upload" will exclude folders ending with "_not_to_upload
  --channel CHANNEL, --name CHANNEL
                        Channel name (arbritary) to upload the resources to. Useful for organizing the resources in the platform.
  --project PROJECT     Project name to add the uploaded resources to after successful upload.
  --retain-pii          Do not anonymize DICOMs
  --retain-attribute RETAIN_ATTRIBUTE
                        Retain the value of a single attribute code specified as hexidecimal integers. Example: (0x0008, 0x0050) or just (0008, 0050)
  --tag TAG             A tag name to be applied to all files
  --publish             Publish the uploaded resources, giving them the status "published" instead of "inbox"
  --mungfilename MUNGFILENAME
                        Change the filename in the upload parameters. If set to "all", the filename becomes the folder names joined together with "_". If one or more
                        integers are passed (comma-separated), append that depth of folder name to the filename.
  --include-extensions INCLUDE_EXTENSIONS [INCLUDE_EXTENSIONS ...]
                        File extensions to be considered for uploading. Default: all file extensions. Example: --include-extensions dcm jpg png
  --exclude-extensions EXCLUDE_EXTENSIONS [EXCLUDE_EXTENSIONS ...]
                        File extensions to be excluded from uploading, in addition to the default exclusions. Default exclusions include common non-medical file
                        extensions (.txt, .json, .xml, .docx, etc.). Use --no-default-exclusions to disable the defaults. Example: --exclude-extensions txt csv
  --segmentation_path FILE
                        Path to the segmentation file(s) or a directory
  --segmentation_names FILE
                        Path to a yaml or csv file containing the segmentation names. If yaml, the file may contain two keys: "segmentation_names" and "class_names".
                        If csv, the file should be in itk-snap label export format, i.e, it should contain the following columns (with no header): index, r, g, b, ...,
                        name
  --ai-model MODEL_NAME
                        Name of a deployed AI model to associate with uploaded segmentations.
  --worklist NAME_OR_ID
                        Worklist of --project to link the uploaded segmentations to, by name or id. A name not found in the project creates a new worklist.
                        Default: "Imported annotations". Annotations only count toward a project through one of its worklists.
  --ai-segmentations {editable,viewable}
                        With --ai-model, how annotators see the AI segmentations in the worklist: as a starting point they can edit (default) or read-only.
  --yes                Automatically answer yes to all prompts
  --transpose-segmentation
                        Transpose the segmentation dimensions to match the image dimensions
  --auto-detect-json    Automatically detect and include JSON metadata files with the same base name as NIFTI files
  --no-auto-detect-json
                        Disable automatic detection of JSON metadata files (default behavior)
  --no-assemble-dicoms  Do not assemble DICOM files into series (default: assemble them)
  --no-default-exclusions
                        Disable the default excluded extensions list. By default, common non-medical file extensions are excluded unless --include-extensions is used.
  --version             show program's version number and exit
  --verbose             Print debug messages

Importing an already-labeled dataset
--------------------------------------

If you already have a labeled dataset in COCO, Pascal VOC, or YOLO format, ``datamint import``
uploads the images and their bounding-box annotations to a Datamint project in one call, instead
of uploading resources and annotations separately.

By default, the format and the file/folder layout (annotations file, images directory, etc.) are
auto-detected from the given path. You'll be shown what was detected and asked to confirm before
anything is uploaded:

.. code-block:: bash

    datamint import ./my_dataset --project MyProject

If detection guesses wrong, or the layout can't be found automatically, tell it the format explicitly
with ``--format`` and supply the paths auto-detection couldn't infer (``--annotations-file``,
``--annotations-dir``, ``--images-dir``, ``--labels-dir``, etc.):

.. code-block:: bash

    datamint import ./my_dataset --project MyProject --format yolo \
        --images-dir ./my_dataset/images --labels-dir ./my_dataset/labels

Use ``--dry-run`` to parse and print a summary (image/box/class counts) without creating the
project or uploading anything, and ``--yes`` to skip the auto-detected-format confirmation prompt.

See all available options by running ``datamint import --help``.

Downloading a project's dataset locally
-----------------------------------------

``datamint download`` fetches a project's resources (and their annotations) and caches
them locally, then prints the one-liner to load them as a PyTorch dataset with the SDK:

.. code-block:: bash

    datamint download --project MyProject

Files are cached under ``~/.datamint``, the same location every ``Dataset`` class already
reads from so the printed snippet (``ImageDataset(project='MyProject')``, or whichever
class matches your data) loads instantly afterward.

Pass ``-o``/``--output`` to also create a browsable, project-scoped view: a folder of
symlinks into the cache, organized as ``<output>/<resource_id>/<filename>``, so you can
inspect the files directly:

.. code-block:: bash

    datamint download --project MyProject -o ./my_data_folder

This requires symlink support (unavailable on some Windows setups without Developer Mode
enabled); the download itself still succeeds even if the browsable view can't be created.

See all available options by running ``datamint download --help``.

Populating a project with example data
---------------------------------------

If you don't have your own annotated data yet, ``datamint example`` downloads a small
public dataset and uploads it into a new Datamint project so you can try the one-line
trainers immediately:

.. code-block:: bash

    datamint example bccd
    datamint example busi --project MyBusiProject

Four datasets are available, one per supported task type:

- ``bccd``: Blood cell object detection (`BCCD <https://github.com/Shenggan/BCCD_Dataset>`_).
- ``busi``: Breast ultrasound 2D segmentation (`BUSI <https://www.kaggle.com/datasets/sabahesaraki/breast-ultrasound-images-dataset>`_).
- ``synapse``: Multi-organ CT 3D segmentation (`Synapse <https://www.kaggle.com/datasets/shinjinidey/synapse-dataset>`_).
- ``fracatlas``: Fracture image classification (`FracAtlas <https://doi.org/10.6084/m9.figshare.22363012>`_).

Downloaded data is cached under ``~/.datamint/examples/<dataset>/`` so re-running the same
command doesn't re-download. It shows up alongside your other local data in
``datamint config --list-local-data`` / ``--clean-local-data``.

You can also populate a project this way without the CLI:

.. code-block:: python

    from datamint.examples import busi_dataset

    busi_dataset.create("MyBusiProject")

``datamint init`` offers this as an option too. Answer "yes" when asked whether to
populate the scaffolded project with example data instead of your own.

See all available options by running ``datamint example --help``.

Training a model
-----------------

The ``datamint train`` command-line tool trains a model on a Datamint project without
writing any Python. It auto-detects the task (segmentation, classification, or detection)
and data format (2D or 3D) from the project's annotations and resources, then picks a
sensible default model if you don't specify one:

.. code-block:: bash

    datamint train --project MyProject --model yolox --max-epochs 20
    datamint train --project MyProject                # auto-detect task, format, and model

To preview the detected plan (task, format, model, hyperparameters) without training, use
``--dry-run``:

.. code-block:: bash

    datamint train --project MyProject --dry-run

Or run the guided wizard, which walks you through the same choices and confirms the plan
before starting:

.. code-block:: bash

    datamint train --interactive

Advanced training options (custom losses, transforms, encoders, ``trainer_kwargs``, etc.)
are intentionally not exposed here — use the Python SDK instead, see
:doc:`Training your Model <trainer_api>`.

If you interrupt a run with Ctrl+C, a resumable checkpoint is saved and the run's MLflow
``run_id`` is printed. Resume it with ``--resume``:

.. code-block:: bash

    datamint train --project MyProject --model yolox --resume <run_id>

``--resume`` is not supported with ``--model nnunet``, which manages its own
checkpointing/resuming.

See all available options by running ``datamint train --help``.

Running local inference
------------------------

The ``datamint inference`` command-line tool runs a registered Datamint model against a
local file, without writing any Python. It loads the model via MLflow
(``models:/<name>/latest``), runs it against the given file, and prints the resulting
predictions:

.. code-block:: bash

    datamint inference file.png --model-name MyModel

Models are looked up by project. By default, the project name is assumed to be the same
as ``--model-name``. If the model was registered under a different project, pass
``--project`` explicitly:

.. code-block:: bash

    datamint inference file.png --model-name my-model-alias --project MyProject

To also save a visualization of the predictions overlaid on the input file, use
``--output``:

.. code-block:: bash

    datamint inference file.png --model-name MyModel --output result.png

Estimating prediction uncertainty
+++++++++++++++++++++++++++++++++

Add ``--uncertainty`` to also compute an uncertainty score for each prediction:

.. code-block:: bash

    datamint inference file.png --model-name MyModel --uncertainty

The score ranges from 0 (confident) to 1 (maximally uncertain). It is a predictive
entropy computed from the model's own output probabilities in a single forward pass, a
cheap proxy rather than a calibrated estimate. Off by default since it is not needed
for a normal prediction.

The underlying functions live in :mod:`datamint.utils.uncertainty` and can be called
directly, or reached from the Python API with
``model.predict(resources, params={'compute_uncertainty': True})``.

See all available options by running ``datamint inference --help``.