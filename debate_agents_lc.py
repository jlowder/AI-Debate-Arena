from openai import OpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


class DebateAgent:
    def __init__(
        self,
        model_name,
        system_prompt,
        temperature=0.8,
        base_url="http://localhost:11434/v1",
        api_token="ollama",
    ):
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.client = OpenAI(base_url=base_url, api_key=api_token or "ollama")

    def respond(self, input_text, history):
        """Generate a response based on the input and conversation history"""
        # Prepare messages for API call
        messages = [{"role": "system", "content": self.system_prompt}]

        # Convert history to API format
        for msg in history:
            if isinstance(msg, HumanMessage):
                messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                messages.append({"role": "assistant", "content": msg.content})
            elif isinstance(msg, SystemMessage):
                messages.append({"role": "system", "content": msg.content})

        # Add current input
        messages.append({"role": "user", "content": input_text})

        # Make call to OpenAI-compatible API
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
        )

        # Extract token usage if available
        tokens_used = 0
        if response.usage:
            tokens_used = response.usage.total_tokens

        content = response.choices[0].message.content if response.choices else "No response generated."
        return content, tokens_used


def should_continue_debate(judge_agent, conversation_history, max_rounds=10):
    """Ask the judge if the debate should continue or if there's enough information to declare a winner"""
    judge_prompt = """
    Based on the debate so far, do you have enough information to make a final judgment, or should the debaters continue?

    You should recommend stopping the debate ("JUDGMENT READY") if:
    - Both sides have presented at least one argument
    - There has been some attempt at rebuttal
    - You can form a reasonable opinion based on what's been said, even if it's not definitive
    - The topic is one where a layperson can reasonably judge (like ethical or practical matters)

    You should recommend continuing ("CONTINUE") only if:
    - One side hasn't presented a meaningful argument
    - There's been no rebuttal from either side
    - Critical information is missing that would be necessary for any judgment

    Respond with either:
    "JUDGMENT READY" if you have enough information to make a final decision
    "CONTINUE" if more rounds would be beneficial

    Additionally, provide a brief explanation (1 sentence) of your reasoning after stating your decision.
    For example: "JUDGMENT READY - Both sides have presented arguments and there's enough information to make a reasonable judgment."
    Or: "CONTINUE - The con side hasn't provided a substantive counter-argument yet."

    Do not include any other text in your response.
    """

    judge_response, _ = judge_agent.respond(judge_prompt, conversation_history)

    print(f"Judge's decision: {judge_response}")

    # Parse the judge's response
    response_upper = judge_response.strip().upper()
    if "JUDGMENT READY" in response_upper:
        return False  # Stop the debate
    else:
        return True  # Continue the debate


def run_debate(
    topic,
    pro_temp=0.8,
    con_temp=0.8,
    judge_temp=0.5,
    max_rounds=10,
    model_name="gemma4:e2b",
    base_url="http://localhost:11434/v1",
    api_token="ollama",
):
    # Create debate agents with different personas and temperatures
    pro_agent = DebateAgent(
        model_name,
        "You are an optimistic advocate. Support the topic with logic and enthusiasm. Be brief.",
        pro_temp,
        base_url=base_url,
        api_token=api_token,
    )

    con_agent = DebateAgent(
        model_name,
        "You are a skeptical critic. Find flaws in the opponent's logic and argue against the topic. Be brief.",
        con_temp,
        base_url=base_url,
        api_token=api_token,
    )

    judge_agent = DebateAgent(
        model_name,
        "You are a decisive judge who can make reasonable judgments on practical matters. You don't need perfect information to make a call - you can make a judgment based on the arguments presented even if they aren't exhaustive. When asked if the debate should continue, provide a brief explanation of your reasoning.",
        judge_temp,
        base_url=base_url,
        api_token=api_token,
    )

    final_judge_agent = DebateAgent(
        model_name,
        "You are a neutral judge. Summarize the key points of both sides and declare a logical winner.",
        judge_temp,
        base_url=base_url,
        api_token=api_token,
    )

    print(f"\n--- DEBATE TOPIC: {topic} ---\n")

    # Initialize conversation history
    conversation_history = []
    initial_prompt = f"The topic is: {topic}. Start the debate."
    conversation_history.append(HumanMessage(content=initial_prompt))

    # Track total tokens used
    total_tokens = 0

    # Run debate rounds dynamically
    round_count = 0
    while round_count < max_rounds:
        round_count += 1
        print(f"\n--- ROUND {round_count} ---")

        # Proponent speaks
        pro_input = "Present your argument."
        pro_response, pro_tokens = pro_agent.respond(pro_input, conversation_history)
        total_tokens += pro_tokens
        print(f"PRO (Tokens: {pro_tokens}): {pro_response}\n")
        conversation_history.append(AIMessage(content=f"Proponent: {pro_response}"))

        # Opponent responds
        con_input = "Respond to the proponent's argument."
        con_response, con_tokens = con_agent.respond(con_input, conversation_history)
        total_tokens += con_tokens
        print(f"CON (Tokens: {con_tokens}): {con_response}\n")
        conversation_history.append(AIMessage(content=f"Opponent: {con_response}"))

        # Ask the judge if we should continue
        if round_count < max_rounds:
            print("--- CHECKING IF DEBATE SHOULD CONTINUE ---")
            if not should_continue_debate(
                judge_agent, conversation_history, max_rounds
            ):
                break

    # Judge's final verdict
    print(f"--- FINAL JUDGMENT (after {round_count} rounds) ---")
    judge_input = "Provide your final judgment based on all arguments presented. Summarize the key points of both sides and declare a logical winner. Do not declare a tie - always pick a winner no matter how close it is, and defend your decision."
    judge_response, judge_tokens = final_judge_agent.respond(
        judge_input, conversation_history
    )
    total_tokens += judge_tokens
    print(f"--- JUDGE'S VERDICT (Tokens: {judge_tokens}) ---\n{judge_response}")

    # Display total token usage
    print(f"\n--- TOKEN USAGE REPORT ---")
    print(f"Total tokens used: {total_tokens}")
    print(f"Total rounds: {round_count}")


if __name__ == "__main__":
    topic = (
        # "Should Linux distributions move away from X11 entirely in favor of Wayland?"
        "When parking your car in a parking lot, backing-in is better than pulling straight-in"
        # "The Standard Model of particle physics, which includes quarks, leptons, bosons, and antimatter, is not a complete framework for understanding the fundamental nature of the Universe."
        # "String theory should be considered a failure since it has not been able to unify theories of everything by now. Scientists should stop spending resources on it and move on."
        # "The USA should acquire Greenland"
    )
    # Example with different temperatures for each persona
    run_debate(topic, pro_temp=0.9, con_temp=0.7, judge_temp=0.3, max_rounds=5)
