from pkg.billing import calc_total


def render(prices, tax_rate):
    return f"Total due: {calc_total(prices, tax_rate):.2f}"
