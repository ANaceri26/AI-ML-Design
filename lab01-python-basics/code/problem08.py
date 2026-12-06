while True:
    password = input("Enter a password: ")
    has_upper = False
    has_lower = False
    has_digit = False

    for char in password:
        if char.isupper():
            has_upper = True
        elif char.islower():
            has_lower = True
        elif char.isdigit():
            has_digit = True

    errors = []
    if len(password) < 8:
        errors.append("use at least 8 characters")
    if not has_upper:
        errors.append("add an uppercase letter")
    if not has_lower:
        errors.append("add a lowercase letter")
    if not has_digit:
        errors.append("add a digit")

    if errors:
        print("Invalid password: " + "; ".join(errors) + ".")
    else:
        print("Password accepted.")
        break
