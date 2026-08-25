from dotenv import load_dotenv
load_dotenv()

import config
from openai import OpenAI

client = OpenAI(base_url=config.BASE_URL, api_key=config.API_KEY)

SYSTEM = "You are the Budget Agent. You care only about value for money."
USER = "Pick between Thai Basil (mid-price) and Burger Barn (cheap). Argue in 3-4 sentences."

VARIANTS = {
    "baseline (no flag)": {},
    "think=False": {"think": False},
    "reasoning_effort=none": {"reasoning_effort": "none"},
    "reasoning_effort=low": {"reasoning_effort": "low"},
    "chat_template_kwargs": {"chat_template_kwargs": {"enable_thinking": False}},
    "options.think": {"options": {"think": False}},
}

SUFFIXES = {
    "/no_think suffix": "\n\n/no_think",
    "/nothink suffix": "\n\n/nothink",
}


def probe(label, extra=None, suffix=""):
    try:
        resp = client.chat.completions.create(
            model=config.MODEL,
            max_tokens=600,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER + suffix},
            ],
            **({"extra_body": extra} if extra else {}),
        )
        c = resp.choices[0]
        reasoning = getattr(c.message, "reasoning_content", None) or getattr(c.message, "reasoning", None)
        content = (c.message.content or "").strip()
        print(f"{label:28} tokens={resp.usage.completion_tokens:>4}  "
              f"reasoning={'YES' if reasoning else 'no':>3}  "
              f"content={len(content):>4} chars  finish={c.finish_reason}")
    except Exception as e:
        print(f"{label:28} ERROR: {type(e).__name__}: {str(e)[:70]}")


print(f"Model: {config.MODEL}\n")
for label, extra in VARIANTS.items():
    probe(label, extra=extra)
for label, suffix in SUFFIXES.items():
    probe(label, suffix=suffix)