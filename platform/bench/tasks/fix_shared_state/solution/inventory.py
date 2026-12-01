class Inventory:
    def __init__(self, items=None):
        self.items = dict(items or {})

    def add(self, name, qty=1):
        self.items[name] = self.items.get(name, 0) + qty

    def remove(self, name, qty=1):
        have = self.items.get(name, 0)
        if name not in self.items or qty > have:
            raise ValueError(f"not enough {name!r} in stock")
        if have == qty:
            del self.items[name]
        else:
            self.items[name] = have - qty

    def count(self, name):
        return self.items.get(name, 0)
