def subtotal(cart):
    return round(sum(price * qty for _, price, qty in cart.lines), 2)
