RISKY = {"create_file", "write_code"}


def needs_confirm(intents):
    return any(i in RISKY for i in intents)
