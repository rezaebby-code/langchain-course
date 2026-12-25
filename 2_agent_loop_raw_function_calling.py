
from dotenv import load_dotenv

import ollama

from langsmith import traceable

load_dotenv()

MAX_ITERATIONS = 3

MODEL = "qwen3:1.7b"
#MODEL = "gpt-4o"
#MODEL = "gpt-4o-mini"
#MODEL = "gpt-4.1-mini"

#@tool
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
    
#@tool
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
    print(f"   >> Executing apply_discount(price={price}), discount_tier='{discount_tier}'")
    discount_percentage = {"broznze": 5, "silver": 12, "gold": 23}

    discount = discount_percentage.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)

#@tool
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

tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a product in the catalog.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "Name of the product, e.g. 'laptop', 'headphones', 'keyboard'",
                    },
                },
                "required": ["product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",
                        "description": "price of the product before discount",
                    },
                    "discount_tier": {
                        "type": "string",
                        "description": "discount tier, e.g. 'bronze', 'silver', 'gold'"
                    },
                },
                "required": ["price", "discount_tier"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Returns how many units of a product are in stock.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "Name of the product, e.g. 'laptop', 'headphones', 'keyboard'"
                    },
                },
                "required": ["product"],
            },
        },
    }
]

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
def ollama_chat_traced(messages):
    return ollama.chat(model=MODEL, tools=tools_for_llm, messages=messages)

#‌ --- Agent Loop --- 

@traceable(name="LangChain Agent Loop")
def run_agent(question:str):
    """Main loop which asks asks questions and returns the discounted price

    Args:
        question (str): User question
    """    

    tools_dict = {"get_product_price": get_product_price,
                  "apply_discount": apply_discount,
                  "check_stock": check_stock
    }

    print(f"Question: {question}")
    print("=" *60)

    messages = [
        {"role": "system", 
        "content": ("You are a helpful shopping assistant. "
                    "You have access to a product catalog tool "
                    "a discount tool " 
                    "and a tool to check the number of items in stock.\n\n"
                    "STRICT RULES - you must follow these exactly:\n" 
                    "1. NEVER guess or assume any product price. " 
                    "You MUST call get_product_price first to get the real price.\n" 
                    "2. Only call apply_discount AFTER you have received " 
                    "a price from get_product_price. Pass the excat price " 
                    " returned by get_product_price - do NOT pass a made-up number.\n" 
                    "3. NEVER calculate discounts yourself using math. " 
                    "Always use the apply_discount tool.\n" 
                    "4. If the user does not specify a discount tier, " 
                    "ask them which tier to use - do NOT assume one."
                    "5. If the product name is given in plural, use the singular form when calling tools."
                    ),
        },
        {"role": "user", "content": question},
    ]

    for iteration in range(1, MAX_ITERATIONS + 1): 
        print(f"\n--- Iteration {iteration} ---")
        
        response = ollama_chat_traced(messages=messages)
        ai_message = response.message

    
        tool_calls = ai_message.tool_calls

        # If no tool calls, this is the final answer
        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content

        # Process only the FIRST tool call - force one tool per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = tool_call.function.arguments
   
        print(f"   [Tool Selected] {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        observation = tool_to_use(**tool_args)

        print(f"  [Tool Result] {observation}")

    
        messages.append(ai_message)
        messages.append(
            {
                "role": "tool",
                "content": str(observation),
            }
        )


    print(f"ERROR: Max iterations reached without a final answer")

if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
#    result = run_agent("What is the price of a laptop after applying a gold discount?")
    result = run_agent("How many laptops are in stock?")
