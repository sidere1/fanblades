import os
os.chdir('/home/silouane/Documents/fanblades/')
import sys 
print(sys.executable)
print(sys.path)
import numpy as np

from fanblades.processing.bem_fan import Fan, PolarDatabase, optimize_for_power
from fanblades.visu.visu import print_results, plot_results, plot_hub_tip_sections

if __name__ == "__main__":
    fan = Fan()
    fan.validate()
 
    polar = PolarDatabase("data/polar_naca.csv")
 
    results = optimize_for_power(fan, polar)
 
    print_results(fan, results)
    plot_results(fan, results)
    plot_hub_tip_sections(results)