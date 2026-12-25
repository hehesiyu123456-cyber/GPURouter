"""Generate two desensitised, dependency-free Specctra example boards for the beta package."""
from __future__ import annotations

import os


def make_dsn(path: str, name: str, nets: int, width_mil: int = 2000, height_mil: int = 1600) -> None:
    """Four-to-six pad 2-layer demo with no author/project metadata."""
    # Two rows of through-hole pad pairs: N1..Nn on TopLayer/BottomLayer.
    pins = []
    components = []
    networks = []
    for i in range(nets):
        y = 300 + i * (height_mil - 600) / max(1, nets - 1)
        comp = f"R{i + 1}"
        components.append(f'    (component R (place {comp} 500 {y:.1f} front 0))')
        components.append(f'    (component R (place C{i + 1} {width_mil - 500} {y:.1f} front 0))')
        networks.append(f'  (net N{i + 1} (pins {comp}-1 C{i + 1}-1))')
    pins = ["    (pin pad60 1 0 0)"]
    dsn = "\n".join([
        f'(pcb {name}',
        '  (resolution mil 1000)',
        '  (structure',
        '    (layer TopLayer (type signal))',
        '    (layer BottomLayer (type signal))',
        f'    (boundary (path 0 0 0 {height_mil} {width_mil} {height_mil} {width_mil} 0 0 0))',
        '    (rule (clear 6.05) (width 10))',
        '    (via via0)',
        '  )',
        '  (library',
        '    (padstack pad60 (shape (circle 60 0 0)))',
        '    (image R',
        *pins,
        '    )',
        '    (padstack via0 (shape (circle 24 0 0)))',
        '  )',
        '  (placement',
        *components,
        '  )',
        '  (network',
        *networks,
        '  )',
        ')',
    ])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(dsn + "\n")


def main() -> None:
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
    make_dsn(os.path.join(base, "example_2layer_4pad.dsn"), "example_2layer_4pad", 2)
    make_dsn(os.path.join(base, "example_2layer_6pad.dsn"), "example_2layer_6pad", 3)
    print("examples ->", base)


if __name__ == "__main__":
    main()
