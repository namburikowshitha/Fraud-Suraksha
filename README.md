# Fraud Suraksha - AI-Powered Fraud Detection Assistant

An intelligent assistant that helps you detect potential fraud and scams using AI technology. The application supports both voice and text input for easy interaction.

## Features

- 🎤 Voice input using Vosk (offline speech recognition)
- 💬 Text input support
- 🤖 AI-powered fraud detection
- 🔊 Text-to-speech output
- 🔍 Real-time analysis of suspicious situations
- 📱 User-friendly interface

## Prerequisites

- Python 3.8 or higher
- Windows 10 or higher
- Microphone (for voice input)
- Speakers (for voice output)
- Google API key (for AI functionality)

## Installation

1. Clone or download this repository
2. Run `run.bat` to set up the environment:
   - It will create a virtual environment
   - Install all required dependencies
   - Download the Vosk model
   - Create a `.env` file template

3. Edit the `.env` file and add your Google API key:
   ```
   GOOGLE_API_KEY=your_google_api_key_here
   ```

## Usage

1. Double-click `run.bat` to start the application
2. Choose your preferred input method:
   - Click the microphone button for voice input
   - Type your message in the text box
3. Wait for the AI to analyze your input
4. Listen to or read the response

## Troubleshooting

If you encounter any issues:

1. **Voice Recognition Not Working**
   - Check if your microphone is properly connected
   - Ensure microphone permissions are enabled
   - Try speaking clearly and in a quiet environment

2. **AI Not Responding**
   - Verify your Google API key is correctly set in the `.env` file
   - Check your internet connection
   - Try restarting the application

3. **Installation Issues**
   - Make sure Python is installed and added to PATH
   - Try running `run.bat` as administrator
   - Delete the `.venv` folder and run `run.bat` again

## Support

For support or to report issues, please create an issue in the repository.

## Disclaimer

This tool provides analysis based on known patterns but cannot guarantee detection of all scams. Always exercise caution with suspicious communications.