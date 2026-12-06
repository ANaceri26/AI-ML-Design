x = float(input("Enter x: "))
y = float(input("Enter y: "))

# int removes the decimal part, toward zero.
x = int(x)
y = int(y)

if x > y:
    print("Invalid range: x must be less than or equal to y.")
else:
    total = 0
    number = x
    while number <= y:
        total += number
        number += 1
    print("Integer limits:", x, y)
    print("Sum:", total)
