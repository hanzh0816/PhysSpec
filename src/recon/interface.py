"""File interface shared by single-scene reconstruction methods."""

from contextlib import contextmanager
import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from utils.paths import create_output_dir

from .observation import validate_observation


@contextmanager
def method_input(directory):
    """Present the same three files even when an archived dataset also contains labels."""
    filenames = ("rgb.png", "depth_m.npy", "camera.json")
    if all(path.name in filenames for path in directory.iterdir()):
        yield directory
        return
    with TemporaryDirectory(prefix="physspec-input-") as tmp:
        view = Path(tmp)
        for name in filenames:
            (view / name).symlink_to(directory / name)
        yield view


def run_method(
    method: str, input_dir: Path, output_dir: Path | None = None, **options
) -> Path:
    """Run methods/<method>/pipeline.py and return the path to its predicted.xml."""
    if not method.isidentifier():
        raise ValueError(f"Invalid method name: {method}")
    module = f"{__package__}.methods.{method}.pipeline"
    try:
        pipeline = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name in (module, module.rpartition(".")[0]):
            raise ValueError(f"No pipeline for method {method!r}") from exc
        raise
    observation = Path(input_dir).expanduser().resolve()
    validate_observation(observation)
    output = create_output_dir(output_dir, "reconstruction", method)
    with method_input(observation) as inputs:
        pipeline.run(inputs, output, **options)
    prediction = output / "predicted.xml"
    if not prediction.is_file():
        raise FileNotFoundError(f"Method {method!r} did not produce {prediction}")
    if ET.parse(prediction).getroot().tag != "mujoco":
        raise ValueError(f"Expected a <mujoco> root in {prediction}")
    return prediction
