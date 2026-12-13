# AI Research Agent

An AI agent that researches any book, research paper or topic you ask about. It searches Wikipedia and the web for background material first, then uses a Google Gemini model through LangChain to write a structured answer with key points and sources.

## How It Works

1. You ask a question, for example: *"What are the main methods used in wind power forecasting research?"*
2. The agent searches **Wikipedia** for encyclopaedic background.
3. The agent searches the **web with DuckDuckGo**, biased towards research papers and articles.
4. The gathered sources are passed to **Gemini** as context.
5. The model returns a structured response: topic, summary, key points, source URLs and the tools that were used.

![Agent workflow](images/agent-workflow.png)

## Example

```text
$ python main.py "What is wind power forecasting?"

Topic: Wind power forecasting

Wind power forecasting is the process of predicting how much electricity
wind turbines will generate over a future period...

Key points:
- Forecasts use weather data, turbine sensor data and statistical or
  machine learning models
- Short-term forecasts help grid operators balance supply and demand
- ...

Sources:
- https://en.wikipedia.org/wiki/Wind_power_forecasting
- ...

Tools used: Wikipedia, DuckDuckGo Web Search
```

## Project Structure

```text
AI-Research-Agent/
├── main.py            # Agent logic, structured response, CLI
├── tools.py           # Wikipedia and DuckDuckGo search tools
├── tests/
│   └── test_tools.py  # Tests that run without an API key or network
├── images/
│   └── agent-workflow.png
├── requirements.txt
└── .env.example
```

## Setup

1. Clone the repository and install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and add your Google AI API key:

   ```text
   GOOGLE_API_KEY=your_key_here
   ```

   You can get a free key from [Google AI Studio](https://aistudio.google.com/apikey). Optionally set `GEMINI_MODEL` to choose a different Gemini model.

3. Ask a question:

   ```bash
   python main.py "Summarise research on hybrid AI and WAsP wind modelling"
   ```

   Or run without arguments for interactive mode:

   ```bash
   python main.py
   ```

## Running Tests

```bash
pip install pytest
pytest
```

The tests fake the search backends and the language model, so they need no API key and no network access.

## Technologies

Python, LangChain, Google Gemini, Pydantic, Wikipedia API, DuckDuckGo Search, python-dotenv

## Author

Muhammad Bilal — Final-year Computer Engineering, COMSATS University.
