from pathlib import Path

from fanblades.processing.bem_fan import Fan, PolarDatabase, optimize_for_power
from fanblades.visu.visu import plot_hub_tip_sections, plot_results, print_results

# Repository root = three levels above this file:
#   src/fanblades/main.py -> src/fanblades -> src -> <repo root>
DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "polar_naca.csv"


def main() -> None:
    fan = Fan()
    fan.validate()

    polar = PolarDatabase(DATA_FILE)

    results = optimize_for_power(fan, polar)

    print_results(fan, results)
    plot_results(fan, results)
    plot_hub_tip_sections(results)


if __name__ == "__main__":
    main()
