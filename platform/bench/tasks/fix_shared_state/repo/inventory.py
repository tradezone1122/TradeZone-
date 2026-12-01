class Inventory:
    def __init__(self, items={}):
        self.items = items

    def add(self, name, qty=1):
        self.items[name] = self.items.get(name, 0) + qty

    def remove(self, name, qty=1):
        self.items[name] -= qty

    def count(self, name):
        return self.items.get(name, 0)
