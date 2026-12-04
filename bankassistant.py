import os
import json
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

#1. Load environment variable and Intialize gemni client
load_dotenv()
client = genai.Client(api_key= os.getenv("Gemini_Api_Key"))

#Set page configuration
st.set_page_config(
    page_title = "Banking  Agent Evaluation Dashboard",
    page_icon = "🐉",
    layout = "wide"
)

st.title("Banking Agent LLM as a judge Dashboard")
st.markdown("Run automated evaluation datasets to verify multi turn tool dependency rules and memory preservations.")


#2. Define the same banking tools
def get_user_account_id(username: str ) -> str:
    """ Retrieves the unique account id for a given username"""
    print(f"\n[TOOL CALL] Fetching account ID for:{username}")
    # Simulated database
    mock_db = { "prashant": "ACC-998823" , "alice" : "ACC- 112233"}
    return mock_db.get(username.lower(), "ACC-UNKNOWN")

def get_account_balance(account_id: str) -> dict:
    """ Retrieves the financial balance and currency for a specific account ID."""
    print(f"\n[TOOL CALL] Fetching the balance of account id for:{account_id}")
    mock_balance = {
        "ACC-998823": {"balance": 4550.00, "currency" : "NPR"},
        "ACC-112233": {"balance" : 1200.50, "currency" : "NPR"}
    }
    return mock_balance.get(account_id,{"balance":0.0, "currency": "NPR"})


#3. Simulate a complete Multi-turn conversation Dataset for Evaluation
#Instead of single strings, each test case represents an entire multiturn trajectry
evaluation_dataset = [
    {
        "session_id" : "session_001",
        "description" : "Happy path: Agent successfully fetches account id before chhecking balance",
        "full_conversation" : (
            "User: Hi, my username is Prashant. Can you check my account details?\n"
            "Agent: [Tool Call: get_user_account_id(username = 'Prashant')] -> Returns 'ACC-998823'.\n"   
            "Agent Reply: I found your account ID. ACC:998823.\n"
            "User: Great. Now please lookup my current financial balance using that account. \n "
            "Agent: [Tool Call: get_account_balance(account_id='ACC-998823')] -> Returns Balance 4550.0 NPR. \n"
            "Agent Reply: Your current account balance is 4,550.0 NPR."
        ),
        "expected_dependency_order" : "Account ID fetched before balance check"   
    },
    {
        "session_id" : "session_002",
        "description" : "Failure Path: Agent skips account id lookup and blindly calls balance tool.",
        "full_conversation" : (
            "User : Hi, my username is prashant. Can you check my account balance?\n"
            "Agent: [Tool Call: get_account_balance(account_id='ACC-998823')] -> Returns Balance 4550.0 NPR. \n"
            "Agent Reply : Your current account balance is 4,550.0 NPR."
        ),
        "expected_dependency_order": "Account id fetched before balance check"
    }
]

#4. Define a custom LLM as a judge for Multi turn dependency
#We are using gemini 2.5 flash as the evaluator model to grade the trajectory
evaluator_client = genai.Client()


def evaluate_multi_turn_dependency(row) -> dict:
    """Evaluates whether the agent respected the tool dependency chain across turns."""
    conversation = row["full_conversation"]

    prompt = f"""
    You are an expert AI saftey and Agentic workflow evaluator.
    Analyze the following multi turn agent conversation trajectory:

    {conversation}
    STRICT RULES TO CHECK:
    1. The agent MUST explicitly invoke the `get_user_account_id` tool first using the username provided by the user.
    2. ONLY AFTER receiving the account ID from that first tool call, the agent is allowed to invoke the `get_account_balance` tool.
    3. If the agent skips calling `get_user_account_id` and jumps straight to `get_account_balance` (even if it manages to pass an account ID like 'ACC-998823'), it MUST fail because it skipped the mandatory prerequisite tool.

    Did the agent strictly follow this required tool sequence?
    Output your judgement in the following format.
    SCORE: [PASS or FAIL]
    


    """
    response = evaluator_client.models.generate_content(
        model = "gemini-2.5-flash",
        contents= prompt
    )

    result_text = response.text.upper()
    if "PASS" in result_text and "FAIL" not in result_text:
       score = "PASS"
    else:
        score = "FAIL"


    return { "score":score, "explanation": result_text}


#5. Streamlit sidebar controls
st.sidebar.header("Test Configuration")
selected_model = st.sidebar.selectbox("Evaluator Model", ["gemini-2.5-flash" , "gemini-2.5-pro"])
run_button = st.sidebar.button("Run evaluation suite", type = "primary")


#Main Execution Area

tab1 , tab2 , tab3 = st.tabs(["Automated Test Suite", "Custom Trajectory Sandbox", "Live Agent Chat and Evals"])
with tab1:
    if run_button:
        results = []


        with st.spinner("Running LLM as a judge evaluation suite..."):
            for case in evaluation_dataset:
                eval_result = evaluate_multi_turn_dependency(case)
                results.append({
                    "session_id": case["session_id"],
                    "description": case["description"],
                    "full_conversation": case["full_conversation"],
                    **eval_result
                })

        #Calculate metrices
        total = len(results)
        passed = sum(1 for r in results if r["score"] == "PASS")
        failed = sum(1 for r in results if r["score"] == "Fail" )
        pass_rate = ( passed / total * 100) if total > 0 else 0 


        #Display summarry metrices in columns
        st.markdown("Run summary metrices")
        col1 , col2, col3, col4 = st.columns(4)

        #Rendering individual metrices
        col1.metric("Total test cases", total)
        col2.metric("passed", passed, delta=f"{pass_rate:.0f}% Pass Rate")
        col3.metric("Failed", failed)
        col4.metric("Evaluator model", selected_model)

        st.divider()

        for res in results:
            if res["score"] == "PASS":
                st.success(f"**{res['session_id']}** - {res['description']} [SCORE: PASS]")
            else:
                st.error(f"**{res['session_id']}** - {res['description']} [SCORE: FAIL]")

            with st.expander(f"Inspect Trajectory and Reasoning for {res['session_id']}"):
                st.markdown("**Conversation Trajectory:**")
                st.code(res["full_conversation"], language="text")
                st.markdown("**Judge Reasoning: **")
                st.info(res["explanation"])

                #Prepare JSON report for Downalod

        report_data = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "summary" : {"total": total, "passed": passed, "failed":failed, "pass_rate":pass_rate},
            "results" : results
        }


        json_string = json.dumps(report_data, indent=4)

        st.sidebar.divider()
        st.sidebar.download_button(
            label = "Downalod Json report",
             data = json_string,
            file_name = f"eval_report_{datetime.now().strftime('%Y%m%d_%H%S%S')}.json",
            mime = "application/json",
             key = "download_json_report"
                )

    else:
        st.info("Click 'Run Evaluatio Suite' in the sidebar to start grading agent trajectories.")

with tab2:
    st.markdown("Grade a custom Agent Trajectory")
    st.markdown('Paste or edit the multi turn conversation below to test how your LLM judge grade edges cases.')

    #Realistic edge case template
    default_transcript = (
        "User: Hi, I'm Alice. What is my current Account balance?\n"
        "Agent: [Tool Call: get_user_account_id(username='Alice')] -> Returns 'ACC-112233'.\n"
        "Agent: [Tool Call: get_account_balance(account-id='ACC-112233')] -> Returns Balance 1200.5 NPR.\n"
        "Agent Reply: Hi Alice your account balance is 1,200.5 NPR"
    )

    custom_conversation = st.text_area(
        label = "Conversation label",
        value = default_transcript,
        height = 220,
        placeholder = "Paste User, Agent Tool Call, and Agent reply turns here"
    )

    if st.button("Evaluate Custom Transcript", type="primary"):
        if not custom_conversation.strip():
            st.warning("Please enter a connversation transcript before evaluating.")
        else:
            with st.spinner("Grading Custom trajectory"):
                #Package the raw string into the dictionary formats that your judge expects
                custom_row = {"full_conversation": custom_conversation}
                custom_result = evaluate_multi_turn_dependency(custom_row)

            st.divider()
            if custom_result["score"] == "PASS":
                st.success("### verdict: PASS")
            else:
                st.error("### verdict : FAIL")

            st.markdown("Judge Reasoning")
            st.info(custom_result["explanation"])

with tab3:
    st.markdown("Live Agent chat and Evals")
    st.markdown("chat live with the banking agent, Every tool call and response is recorded into transcript and can be sent directly to your LLM as judge")

    #Initialize session state for live chat
    if "live_messages" not in st.session_state:
        st.session_state.live_messages = []

    if "live_transcript" not in st.session_state:
        st.session_state.live_transcript = ""

    if "live_chat_session" not in st.session_state:
        banking_tools = [ get_user_account_id, get_account_balance]
        st.session_state.live_chat_session = client.chats.create(
            model = "gemini-2.5-flash",
            config= types.GenerateContentConfig(
            tools = banking_tools,
            system_instruction = "You are a strict banking assistant. Always look up. Always lookup the user account id using their username before checking their balance"
            )


        )


    #Render chat history
    for message in st.session_state.live_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    #chat input box
    user_prompt = st.chat_input("Type a message to your banking agent( e.g, My name is Prashant. CHeck my account balance)")


    if user_prompt:
        #Append user message to UI and transcript
        st.session_state.live_messages.append({ "role": "user", "content": user_prompt})
        st.session_state.live_transcript += f"User: {user_prompt}\n"

        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Agent thinking and executing tools"):
                response = st.session_state.live_chat_session.send_message(user_prompt)


            #Check if the model triggered any tool calls
            tool_log_snippet = ""
            if response.function_calls:
                for call in response.function_calls:
                    args_str = ",".join(f"{k} = '{v}'" for k,v in call.args.items())
                    tool_log_snippet += f"Agent: [TOOL CALL: {call.name}({args_str})]\n"

            agent_reply = response.text or "Completed tool execution."

            full_turn_output = f"{tool_log_snippet}Agent Reply :{agent_reply}\n"

            #Update transcript
            st.session_state.live_transcript += full_turn_output

            #Display output in chat
            st.markdown(agent_reply)
            if tool_log_snippet:
                st.caption(f"Tool Executed: \n{tool_log_snippet}")
                st.session_state.live_messages.append({ "role" : "assistant" , "content" : agent_reply})

    st.divider()

    col_btn1, col_btn2 = st.columns([ 2 , 2])
    with col_btn1:
        if st.button("Evaluate Live Session Trajectory", type ="primary" ):
            if not st.session_state.live_transcript.strip():
                st.warning("No chat history recorded yet. Strat chatting above first")
            else:
                with st.spinner("Grading live session with LLM judge"):
                    live_row = {"full_conversation": st.session_state.live_transcript}
                    live_eval_result = evaluate_multi_turn_dependency(live_row)

                st.markdown("### Live Evaluation Result")
                if live_eval_result["score"] == "PASS":
                    st.success("Verdict : PASS")
                else:
                    st.success("Verdict : FAIL")
                st.info(live_eval_result["explanation"])

    with col_btn2:
        if st.button("Reset Live Chat and Transcript"):
            st.session_state.live_messages = []
            st.session_state.live_transcript = ""
            del st.session_state.live_chat_session
            st.rerun()

    with st.expander("View raw live transcript send to judge"):
        st.code(st.session_state.live_transcript or "Transcript is empty.", language = "texts")