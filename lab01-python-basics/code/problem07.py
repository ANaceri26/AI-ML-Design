def get_grade(score):
    if score < 0 or score > 100:
        return "Invalid score"
    if score >= 90:
        return "A"
    elif score >= 80:
        return "B"
    elif score >= 70:
        return "C"
    elif score >= 60:
        return "D"
    elif score >= 50:
        return "E"
    else:
        return "F"


score = float(input("Enter a score: "))
result = get_grade(score)
print("Result:", result)

scores = [95, 82, 76, 65, 50, 105]
print("Score | Letter grade")
for score in scores:
    print(f"{score:5} | {get_grade(score)}")
