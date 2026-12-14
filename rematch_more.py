from rematch import MATCHES, run

if __name__ == "__main__":
    run(MATCHES, "locked.json", False)
    run(
        {"tennis": [72, 176], "basketball": [45, 185, 235], "soccer": [242]},
        "additional.json",
        False,
    )
