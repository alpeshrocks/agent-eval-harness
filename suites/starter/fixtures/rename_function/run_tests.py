import pkg
from pkg.report import render

assert pkg.compute_total([10.0, 5.0], 0.2) == 18.0
assert render([10.0, 5.0], 0.2) == "Total due: 18.00"
assert not hasattr(pkg, "calc_total")
print("ok")
