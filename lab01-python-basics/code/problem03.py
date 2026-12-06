x = float(input("Enter x: "))
y = float(input("Enter y: "))
z = float(input("Enter z: "))

# This program uses whole-number limits and a positive interval.
if not (x.is_integer() and y.is_integer() and z.is_integer()):
    print("Enter whole numbers for x, y, and z.")
elif z <= 0:
    print("The interval must be greater than zero.")
elif x > y:
    print("Invalid range: x must be less than or equal to y.")
else:
    x, y, z = int(x), int(y), int(z)
    for i in range(x, y + 1, z):
        print(i)
