import inspect
import re

import ollama
from dotenv import load_dotenv
from langsmith import traceable

load_dotenv()

MAX_ITERATIONS = 10

MODEL = "qwen3:1.7b"
# MODEL = "gpt-4o"
# MODEL = "gpt-4o-mini"
# MODEL = "gpt-4.1-mini"


# @tool
@traceable(run_type="tool")
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog.

    Args:
        product (str): Name of the product

    Returns:
        float: price of the product
    """
    print(f"   >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}

    return prices.get(product, 0)


# @tool
@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available discount tiers: bronze, silver, gold

    Args:
        price (float): price of the product before discount
        discount_tier (str): discount tier


    Returns:
        float: price after the discount

    """
    print(
        f"   >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')"
    )
    discount_percentage = {"broznze": 5, "silver": 12, "gold": 23}

    price = float(price)
    discount = discount_percentage.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


# @tool
@traceable(run_type="tool")
def check_stock(product: str) -> int:
    """Returns how many units of a product are in stock.

    Args:
        product (str): Name of the product

    Returns:
        int: Number of items in stock.
    """
    print(f"   >> Executing check_stock(product='{product}')")
    items_in_stock = {"laptop": 5, "headphones": 12, "keyboard": 0}

    return items_in_stock.get(product, 0)


tools = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount,
    "check_stock": check_stock,
}


def get_tool_descriptions(tools_dict):
    """_summary_

    Args:
        tools_dict (_type_): _description_

    Raises:
        ValueError: _description_

    Returns:
        _type_: _description_
    """
    descriptions = []
    for tool_name, tool_function in tools_dict.items():
        original_function = getattr(tool_function, "__wrapped__", tool_function)
        signature = inspect.signature(original_function)
        docstring = inspect.getdoc(tool_function) or ""
        descriptions.append(f"{tool_name}{signature} - {docstring}")

    return "\n".join(descriptions)


tool_descriptions = get_tool_descriptions(tools)
tool_names = ", ".join(tools.keys())

react_prompt = f"""
STRICT RULES - you must follow these exactly:
1. NEVER guess or assume any product price. You MUST call get_product_price first to get the real price.
2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the excat price returned by get_product_price - do NOT pass a made-up number.
3. NEVER calculate discounts yourself using math. Always use the apply_discount tool.
4. If the user does not specify a discount tier, ask them which tier to use - do NOT assume one.
5. If the product name is given in plural, use the singular form when calling tools.

Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought:
"""

# NOTE: Ollama can also auto-generate these schemas if you pass the functions
# directly as tools (similar to LangChain's @tool decorator):
#   tools_for_llm = [get_product_price, apply_discount]
# However, this requires your docstrings to follow the Google docstring format
# so Ollama can parse parameter descriptions from the Args section. For example:
#   def get_product_price(product: str) -> float:
#       """Look up the price of a product in the catalog.
#
#       Args:
#           product: The product name, e.g. 'laptop', 'headphones', 'keyboard'.
#
#       Returns:
#           The price of the product, or 0 if not found.
#       """
# We keep the manual JSON version here so you can see what @tool hides from you.


# Helper" traced ollama call
@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(model, messages, options):
    #    return ollama.chat(model=MODEL, tools=tools_for_llm, messages=messages)
    return ollama.chat(model=model, messages=messages, options=options)


# ‌ --- Agent Loop ---


@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    """Main loop which asks asks questions and returns the discounted price

    Args:
        question (str): User question
    """

    print(f"Question: {question}")
    print("=" * 60)

    prompt = react_prompt.format(question=question)
    scratchpad = ""

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")
        full_prompt = prompt + scratchpad

        response = ollama_chat_traced(
            model=MODEL,
            messages=[{"role": "user", "content": full_prompt}],
            options={"stop": ["\nObservation"], "temperature": 0},
        )
        output = response.message.content
        print(f"LLM Output:\n{output}")

        # testing some test LLM responses. Uncomment one output and set a breakpoint at scratchpad += line
        # A: Valid tool and arguement
        # output = "Thought: I need the price first. \n Action: get_product_price\nAction Input: laptop"
        # B: Calling tool with missing arguement(s)
        # output = "Thought: I need the price first.\nAction: get_product_price"
        # C: Calling the second tool with proper arguement(s)
        # output = "Thought: Now apply the discount. \nAction: apply_discount \nAction Input: price=1299.99, discount_tier=gold"

        print(f"  [Parsing] Looking for Final Answer in LLM output...")
        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)
        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print(f"  [Parsed] Final Answer: {final_answer}")
            print("\n" + "=" * 60)
            print(f"Final Answer: {final_answer}")
            return final_answer

        print(f"  [Parsing] Looking for Action and Action Input in LLM output...")
        action_match = re.search(r"Action:\s*(.+)", output)
        action_input_match = re.search(r"Action Input:\s*(.+)", output)

        if not action_match or not action_input_match:
            print(
                "  [Parsing] ERROR: Could not prase Action/Action Input from LLM output"
            )
            break

        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()

        print(f"   [Tool Selected] {tool_name} with args: {tool_input_raw}")

        # split comma-separated args; strip key=prefix if LLM outputs key=value format
        raw_args = [x.strip() for x in tool_input_raw.split(",")]
        args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]

        print(f"  [Tool Executing] {tool_name}(args)...")
        if tool_name not in tools:
            observation = f"Error: Tool '{tool_name}' not found. Available tools: {list[str](tools.keys())}"
        else:
            observation = str(tools[tool_name](*args))

        print(f"  [Tool Result] {observation}")

        scratchpad += f"{output}\nObservation: {observation}\nThought:"

    print(f"ERROR: Max iterations reached without a final answer")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    # result = run_agent("What is the price of a laptop after applying a gold discount?")
    result = run_agent(
        "How many laptops are in stock and what is the price of a laptop after applying a gold discount?"
    )
