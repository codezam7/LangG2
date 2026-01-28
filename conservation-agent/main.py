"""
main.py

Entry point for the Intelligent Animal Conservation Agent.
Handles application startup, user interaction loop, and graceful shutdown.
"""

import sys
import config  # Importing this automatically loads .env and validates API keys
from agents.utils import setup_agent_logger, load_json_data
from agents import create_conservation_graph

# Setup Logger (Console + File)
logger = setup_agent_logger()

def main():
    """
    Main execution loop.
    """
    print("\n" + "="*60)
    print(f"🦁 INTELLIGENT ANIMAL CONSERVATION AGENT")
    print(f"Model: {config.LLM_MODEL_NAME} | Mode: Interactive")
    print("="*60 + "\n")

    # 1. Pre-flight Checks
    logger.info("Performing startup checks...")
    
    # Verify Database
    db = load_json_data("species_data.json")
    if not db:
        print("\n❌ CRITICAL ERROR: Database file 'data/species_data.json' is missing or corrupt.")
        print("   Please run: python scripts/setup_database.py")
        sys.exit(1)
        
    logger.info("Database loaded successfully.")

    # 2. Build the Agent
    try:
        agent = create_conservation_graph()
        logger.info("Agent workflow compiled successfully.")
    except Exception as e:
        logger.critical(f"Failed to compile agent graph: {e}")
        sys.exit(1)

    print("\n✅ System Ready! Type 'exit', 'quit', or 'q' to stop.")
    print("   Example: 'Compare the funding between Javan Rhino and African Elephant'")

    # 3. Interactive Loop
    while True:
        try:
            # Get User Input
            user_input = input("\n👤 You: ").strip()
            
            if not user_input:
                continue
                
            if user_input.lower() in ["exit", "quit", "q"]:
                print("\n👋 Exiting. Goodbye!")
                break

            # Initialize State
            initial_state = {
                "query": user_input,
                "messages": [], # LangGraph handles history appending
                "loop_step": 0,
                "error": None
            }

            print("🤖 Agent is thinking...", end="", flush=True)

            # Execute Graph
            # We use .invoke() for a synchronous run. 
            # In a web app, you might use .stream() to show token generation.
            final_state = agent.invoke(initial_state)
            
            # Extract and Display Response
            # The final response is always in the last message of the history
            response = final_state["messages"][-1].content
            
            # Clear "Thinking..." line
            print("\r" + " "*30 + "\r", end="") 
            print(f"🤖 Agent: {response}")
            
            # Optional: Log the final intent for debugging
            intent = final_state.get("query_analysis", {}).primary_intent
            logger.info(f"Processed query '{user_input}' with intent '{intent}'")

        except KeyboardInterrupt:
            print("\n\n⚠️ Interrupted. Exiting...")
            break
        except Exception as e:
            print(f"\n❌ An error occurred: {e}")
            logger.error(f"Runtime loop error: {e}", exc_info=True)

if __name__ == "__main__":
    main()