"""Hydra entry point for the implemented manufactured-solution experiment."""

import json
from pathlib import Path

from aerotwin.cli import smoke


def main() -> None:
    try:
        import hydra
        from hydra.core.hydra_config import HydraConfig
        from omegaconf import DictConfig, OmegaConf
    except ImportError as exc:
        raise SystemExit("Install the config extra: uv sync --extra config") from exc

    @hydra.main(version_base="1.3", config_path="configs", config_name="smoke")
    def run(cfg: DictConfig) -> None:
        result = smoke(int(cfg.numerics.grid))
        output = Path(HydraConfig.get().runtime.output_dir)
        (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        (output / "resolved.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
        print(json.dumps(result, indent=2))

    run()


if __name__ == "__main__":
    main()
