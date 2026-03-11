# Reading Tool - Article Analysis Website

A web application that helps users improve their reading skills by analyzing news articles, highlighting challenging words and phrases, and providing interactive quizzes.

## Features

- **Article Analysis**: Input a news article URL and extract the content
- **Word Highlighting**: Automatically identifies and highlights challenging words (high school level and above)
- **Interactive Tooltips**: Hover over highlighted words to see definitions and example sentences
- **Reading Comprehension Quiz**: 5 multiple-choice questions based on the article content
- **Immediate Feedback**: Shows correct/incorrect answers with explanations
- **Responsive Design**: Works on desktop and mobile devices

## Installation

1. Activate the conda environment:
   ```bash
   conda activate readingtool
   ```

2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:
   ```bash
   python app.py
   ```

4. Open your browser and go to `http://localhost:5000`

## Usage

1. Enter a news article URL in the input field
2. Click "Analyze Article" to process the content
3. Read the article with highlighted challenging words
4. Hover over highlighted words to see definitions and examples
5. Answer the 5 reading comprehension questions at the bottom
6. Submit your answers to see your score and feedback

## How It Works

### Word Difficulty Analysis
- Uses NLTK's word corpus to identify challenging vocabulary
- Highlights words not in basic English vocabulary
- Identifies long words and complex phrases
- Filters out common stop words and short words

### Quiz Generation
- Generates context-appropriate reading comprehension questions
- Provides multiple choice answers with one correct option
- Offers detailed explanations for each answer

### Interactive Features
- Real-time tooltips with definitions
- Immediate quiz feedback with color coding
- Responsive design for all screen sizes

## Technical Stack

- **Backend**: Flask (Python web framework)
- **Web Scraping**: BeautifulSoup4 and requests
- **Natural Language Processing**: NLTK
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Styling**: Custom CSS with gradients and animations

## File Structure

```
readingtool/
├── app.py                 # Main Flask application
├── templates/
│   └── index.html        # Main HTML template
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Future Enhancements

- Integration with real dictionary APIs (Oxford, Merriam-Webster)
- More sophisticated quiz generation using AI
- User accounts and progress tracking
- Support for different languages
- Advanced text analysis features
- Export functionality for study materials

## Troubleshooting

### Common Issues

1. **Article not loading**: Some websites block automated requests. Try a different news source.
2. **Words not highlighting**: The word difficulty algorithm may need tuning for specific content.
3. **Quiz questions seem generic**: The current version uses sample questions. Future versions will generate content-specific questions.

### Dependencies

Make sure all NLTK data is downloaded. The app will automatically download required data on first run.

## License

This project is open source and available under the MIT License.

