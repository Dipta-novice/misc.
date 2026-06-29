import os
import random
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory
#from langchain.chains import ConversationalRetrievalChain
from langchain.schema import SystemMessage, HumanMessage

# Function to read the transcript file
def read_transcript(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return file.read()

# Function to generate a random file ID
def generate_file_id():
    return random.randint(100000, 999999)

# Function to start chatting with the assistant
def chat_with_transcript(transcript, api_key):
    os.environ["GOOGLE_API_KEY"] = api_key

    # Initialize the LLM
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)

    # Initialize memory
    memory = ConversationBufferMemory(return_messages=True)

    print("\n🤖 Start chatting with the assistant! (type 'exit' to quit)\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break

        # Compose the system message with the transcript as context
        system_message = SystemMessage(content=f"This is the full meeting transcript:\n{transcript}\n\nPlease use it to answer user questions.")
        human_message = HumanMessage(content=user_input)

        # Get response from LLM
        response = llm([system_message, human_message])

        print(f"\nAssistant: {response.content}\n")

def main():
    file_path = input("📄 Enter path to meeting transcript (.txt): ")
    api_key = input("🔑 Enter your Google Generative AI API Key: ")

    transcript = read_transcript(file_path)
    file_id = generate_file_id()

    print(f"🆔 Auto-generated file ID: {file_id}")
    print(f"📄 Transcript loaded ({len(transcript.split())} words)")

    chat_with_transcript(transcript, api_key)

if __name__ == "__main__":
    main()
