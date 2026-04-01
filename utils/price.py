def compute_effective_price(price: float, discount: float) -> float:
    """
    Compute the price after discount percentage.
    discount=10 means 10% off.
    """
    if discount <= 0:
        return round(price, 2)
    return round(price * (1 - discount / 100), 2)