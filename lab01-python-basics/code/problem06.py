def calculate_area(length, width):
    if length < 0 or width < 0:
        return "Only positive values allowed"
    return length * width


length = float(input("Enter length: "))
width = float(input("Enter width: "))
result = calculate_area(length, width)
print("Result:", result)
