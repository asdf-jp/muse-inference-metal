"""Predeclared trial order. Only one GPU worker at a time."""

ENGINES = ("official", "exact", "turbo")


def sequence(i):
    # Rotate who runs first. Reverse the final two blocks.
    rows = [("official", "exact", "turbo"), ("exact", "turbo", "official"),
            ("turbo", "official", "exact"), ("official", "turbo", "exact"),
            ("turbo", "exact", "official")]
    return rows[i % len(rows)]


def schedule(name):
    if name == "all":
        for part in ("warm512", "solo512", "short", "natural", "private512"):
            yield from schedule(part)
    elif name == "warm512":
        for trial in range(5):
            for engine in sequence(trial):
                # The rc6 long shared job already uses a one-output registration.
                job = "shared" if engine == "official" else "register"
                yield f"{engine}:512:{job}:{trial}"
    elif name == "solo512":
        for trial in range(5):
            for engine in sequence(trial + 1):
                job = "solo" if engine == "official" else "shared"
                yield f"{engine}:512:{job}:{trial}"
    elif name == "short":
        for trial in range(5):
            for k in (8, 64):
                for job in ("shared", "private"):
                    for engine in sequence(trial + (job == "private")):
                        yield f"{engine}:{k}:{job}:{trial}"
    elif name == "natural":
        for trial in range(3):
            for engine in sequence(trial):
                yield f"{engine}:8:rp:{trial}"
    elif name == "private512":
        for engine in sequence(2):
            yield f"{engine}:512:private:0"
    else:
        raise ValueError(name)

