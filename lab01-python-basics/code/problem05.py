def fruit_printer(fruits):
    for fruit in fruits:
        print(fruit)


fruits = ["apple", "banana", "orange", "pineapple", "tomato"]
print("Original list:")
fruit_printer(fruits)

fruits.extend(["mango", "grape"])
print("Updated list:")
fruit_printer(fruits)
