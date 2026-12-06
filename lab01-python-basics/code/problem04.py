def square_number(n):
    if not float(n).is_integer():
        return "Enter a whole number"
    if n % 2 == 0:
        return n ** 2
    else:
        return "ODD"


n = float(input("Enter a number: "))
result = square_number(n)
print("Result:", result)
