<div align="center">

# SentinelDesk

**Security-aware agentic helpdesk**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?style=flat-square)
![Lab](https://img.shields.io/badge/Agentic%20Engineering-Lab%2001-475569?style=flat-square)

[Overview](#overview) · [Architecture](#architecture) · [Usage](#usage) · [Testing](#testing)

</div>

## Overview

SentinelDesk is a helpdesk agent for **Sentinel Networks**, a fictional retailer of enterprise firewalls, hardware security keys, and IoT gateways.

### Customer intents

| Customer request | Intent | Example |
| :--- | :--- | :--- |
| Track an order | `track_order` | Has order SN1001 shipped? |
| Check availability | `check_stock` | Is the SG-100 gateway in stock? |
| Get technical support | `technical_support` | How do I configure my gateway? |
| Return a product | `return_request` | Can I return a faulty security key? |
| Request a refund | `refund_request` | Can I get a refund for my order? |

Lab 1 focuses on order tracking and stock checks. Technical support, returns, and refunds require help from a staff member.

## Architecture

The classifier selects the main intent. Python exposes only the matching lookup tool and asks for missing identifiers before entering the loop. Requests outside the five categories use the fallback intent `other`.

```mermaid
flowchart TD
    U[Customer request] --> C[LLM + Pydantic intent classification]
    C -->|Supported with identifiers| A[LLM selects next action]
    C -->|Missing details or unsupported| P[Ask for details or refer to staff]
    A -->|Tool call| G{Execution limits}
    G -->|Allowed| V[Validate and dispatch tool]
    V --> T[Order lookup / Inventory lookup]
    D[(Mock JSON data)] --> T
    T -->|More steps available| A
    T -->|Last step| E
    T -->|Unreadable or invalid data| S
    G -->|Limit reached| S[Stop with reason]
    A -->|No more calls| E{All lookups complete?}
    E -->|Yes| F[Format response from tool results]
    E -->|No| S
```

The intent schema contains `intent`, `order_id`, and `phone`. The two read-only tools are `track_order(order_id, phone)` and `check_stock(sku)`.

Python checks the order ID and phone against the request and the stored record. Phone numbers may contain spaces, dots or hyphens. This consistency check does not authenticate customers.

| Default limit | Behavior |
| :--- | :--- |
| 2,000 input characters | Reject blank or oversized questions before contacting the model. |
| 2 classification attempts | Retry invalid structured output once. |
| 6 model turns after classification | Up to 8 API attempts per question, including classification and retries. Each request allows up to 1,024 output tokens. |
| 8 tool attempts | Reject an oversized batch before executing it. |
| 2 identical calls | Stop before executing a third call with the same normalized arguments. |
| 60 seconds per question | Check elapsed time between operations and cap each SDK timeout at 30 seconds or the remaining budget, whichever is shorter. |

The time budget is checked between operations. A blocking operation can finish after the deadline. Each lookup validates its entire JSON file, so one malformed record or duplicate identifier makes that table unavailable until corrected.

### FIT-HCMUS retries and quota

The [FIT-AI gateway](https://www.fit.hcmus.edu.vn/llm-services/#luu-y) enforces the daily quota for each Moodle K2 key. This class uses USD 3 per student per day. The client follows the server's quota response so changes to that amount require no code changes.

- A temporary HTTP 429 rate limit or HTTP 502/504 gateway failure triggers up to three retries per model turn. The delays are 1, 2 and 4 seconds. A longer numeric `Retry-After` takes precedence.
- All attempts share the same request count and deadline. With `--budget N`, the cap is `N + 2` API attempts. SDK retries are disabled to keep the count accurate.
- A 429 reporting an exhausted daily budget stops immediately. The daily reset is at 07:00 Vietnam time. A 401 or 403 also stops immediately so the user can check the key and model permissions.

Stock checks accept one or more explicit product codes, such as `SG-100` and `FW-200`. Python formats the Vietnamese reply from the lookup results. If the model stops before checking every requested code, the agent reports an incomplete lookup. If the last step completes all lookups, the agent can answer without another model turn.

## Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

Replace `your_school_api_key` in `.env` with your FIT-HCMUS key. The OpenAI SDK connects only to the school endpoint below.

```dotenv
OPENAI_API_KEY=your_school_api_key
OPENAI_BASE_URL=https://api-fit.hcmus.edu.vn/v1
DEMO_MODEL=Qwen-27B
```

Keep `.env` local and never commit API credentials. All sample customer data are fictional.

```bash
python -m sentineldesk.agent "Thiết bị SG-100 còn hàng không?"
```

## Testing

Run offline unit tests (no API key required):

```bash
python -m pytest -q
```

Run all three samples against the FIT-HCMUS model with the following command.

```bash
python run_samples.py
```

| Sample | Expected behavior |
| :--- | :--- |
| Order `SN1001` with matching phone | Report shipping status |
| Inventory `SG-100` and `FW-200` | Report 12 and 0 units, respectively |
| Unknown order `SN9999` | Report that the order cannot be found |

The script prints each trace and updates [runs/buoi1.txt](runs/buoi1.txt) only after all three cases finish with `DONE` and perform the expected lookups. If a case stops, skips a lookup or the file cannot be saved, the script exits with a nonzero status and preserves the previous transcript. Run it directly because redirecting output to that file can erase it before the checks run.

---

*Agentic Engineering · Lab 01 · University of Science, VNU-HCM. Based on the Session 1 course examples, including `s1_03_agent_loop.py` and `s1_04_stop_conditions.py`.*
