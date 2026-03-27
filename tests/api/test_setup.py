import os

# Set your API key
os.environ["GOOGLE_API_KEY"] = "AIzaSyBXX_XMTZDVnbmY5xHko0Lh5sGJWUFxXo8"

from langchain_google_genai import ChatGoogleGenerativeAI

# Test if Gemini works at all
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.1,
    convert_system_message_to_human=True
)

try:
    response = llm.invoke("Say 'Gemini is working with LangChain!'")
    print(" SUCCESS! Gemini works with LangChain")
    print(f"Response: {response.content}")
except Exception as e:
    print(f" FAILED: {type(e).__name__}: {e}")
    print("\nTroubleshooting steps:")
    print("1. Verify GOOGLE_API_KEY is correct")
    print("2. Run: pip install langchain-google-genai --upgrade")
    print("3. Check internet connection (API needs internet)")