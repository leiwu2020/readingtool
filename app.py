from flask import Flask, render_template, request, jsonify
import requests
from bs4 import BeautifulSoup
import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import words, stopwords
import random
import json
import io
import PyPDF2

app = Flask(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/words')
except LookupError:
    nltk.download('words')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

# Word difficulty levels (simplified approach)
HIGH_SCHOOL_WORDS = set(words.words())
STOP_WORDS = set(stopwords.words('english'))

def is_proper_noun(word):
    """Check if a word is likely a proper noun using multiple heuristics"""
    word_lower = word.lower().strip('.,!?;:"()[]{}')
    
    # Skip very short words
    if len(word_lower) < 3:
        return False
    
    # Skip if not capitalized (most proper nouns are capitalized)
    if not word[0].isupper():
        return False
    
    # Check against common proper nouns list
    common_proper_nouns = {
        'america', 'american', 'americans', 'britain', 'british', 'canada', 'canadian',
        'china', 'chinese', 'france', 'french', 'germany', 'german', 'italy', 'italian',
        'japan', 'japanese', 'russia', 'russian', 'spain', 'spanish', 'india', 'indian',
        'australia', 'australian', 'brazil', 'brazilian', 'mexico', 'mexican',
        'google', 'facebook', 'microsoft', 'apple', 'amazon', 'twitter', 'instagram',
        'youtube', 'netflix', 'tesla', 'ford', 'toyota', 'honda', 'nike', 'adidas',
        'mcdonald', 'starbucks', 'coca', 'pepsi', 'walmart', 'target', 'costco',
        'nasa', 'fbi', 'cia', 'who', 'un', 'eu', 'nato', 'unesco', 'unicef',
        'january', 'february', 'march', 'april', 'may', 'june', 'july', 'august',
        'september', 'october', 'november', 'december', 'monday', 'tuesday', 'wednesday',
        'thursday', 'friday', 'saturday', 'sunday', 'new', 'york', 'los', 'angeles',
        'san', 'francisco', 'chicago', 'houston', 'phoenix', 'philadelphia', 'san',
        'antonio', 'san', 'diego', 'dallas', 'san', 'jose', 'austin', 'jacksonville',
        'fort', 'worth', 'columbus', 'charlotte', 'seattle', 'denver', 'washington',
        'boston', 'el', 'paso', 'detroit', 'nashville', 'portland', 'memphis', 'oklahoma',
        'las', 'vegas', 'louisville', 'baltimore', 'milwaukee', 'albuquerque', 'tucson',
        'fresno', 'sacramento', 'mesa', 'kansas', 'atlanta', 'omaha', 'colorado',
        'springs', 'raleigh', 'miami', 'long', 'beach', 'virginia', 'beach', 'oakland',
        'minneapolis', 'tulsa', 'arlington', 'tampa', 'new', 'orleans', 'wichita',
        'cleveland', 'bakersfield', 'aurora', 'anaheim', 'honolulu', 'santa', 'ana',
        'corpus', 'christi', 'riverside', 'lexington', 'stockton', 'toledo', 'st',
        'paul', 'newark', 'greensboro', 'plano', 'henderson', 'lincoln', 'buffalo',
        'jersey', 'city', 'chula', 'vista', 'fort', 'wayne', 'orlando', 'st',
        'petersburg', 'chandler', 'laredo', 'norfolk', 'durham', 'madison', 'lubbock',
        'irvine', 'winston', 'salem', 'glendale', 'garland', 'hialeah', 'reno',
        'chesapeake', 'gilbert', 'baton', 'rouge', 'irving', 'scottsdale', 'north',
        'las', 'vegas', 'fremont', 'boise', 'richmond', 'san', 'bernardino', 'birmingham',
        'spokane', 'rochester', 'des', 'moines', 'modesto', 'fayetteville', 'tacoma',
        'oxnard', 'fontana', 'columbus', 'montgomery', 'moreno', 'valley', 'shreveport',
        'aurora', 'yonkers', 'akron', 'huntington', 'beach', 'little', 'rock', 'augusta',
        'amarillo', 'glendale', 'mobile', 'grand', 'rapids', 'salt', 'lake', 'city',
        'tallahassee', 'huntsville', 'grand', 'prairie', 'knoxville', 'worcester',
        'newport', 'news', 'brownsville', 'overland', 'park', 'santa', 'clarita',
        'providence', 'garden', 'grove', 'chattanooga', 'oceanside', 'jackson',
        'fort', 'lauderdale', 'santa', 'rosa', 'rancho', 'cucamonga', 'port', 'st',
        'lucie', 'tempe', 'ontario', 'vancouver', 'sioux', 'falls', 'springfield',
        'peoria', 'pembroke', 'pines', 'elk', 'grove', 'rockford', 'palm', 'dale',
        'corona', 'salinas', 'pomona', 'pasadena', 'joliet', 'paterson', 'kansas',
        'city', 'torrance', 'syracuse', 'bridgeport', 'hayward', 'fort', 'collins',
        'escondido', 'lakewood', 'naperville', 'dayton', 'hollywood', 'sunnyvale',
        'cary', 'mesquite', 'midland', 'mckinney', 'west', 'covina', 'waterbury',
        'clearwater', 'westminster', 'santa', 'clara', 'san', 'antonio', 'miami',
        'garden', 'grove', 'pearland', 'carlsbad', 'frisco', 'pueblo', 'elizabeth',
        'west', 'jordan', 'inglewood', 'richardson', 'daly', 'city', 'columbia',
        'topeka', 'hartford', 'west', 'valley', 'city', 'broken', 'arrow', 'round',
        'rock', 'murfreesboro', 'high', 'point', 'billings', 'west', 'palm', 'beach',
        'richmond', 'westminster', 'gainesville', 'thornton', 'visalia', 'coral',
        'springs', 'cedar', 'rapids', 'stamford', 'roseville', 'el', 'cajon',
        'concord', 'evansville', 'sterling', 'heights', 'downey', 'westminster',
        'manchester', 'midland', 'elgin', 'thousand', 'oaks', 'simi', 'valley',
        'abilene', 'south', 'bend', 'clifton', 'lowell', 'provo', 'ventura',
        'west', 'covina', 'berkeley', 'richardson', 'pompano', 'beach', 'daly',
        'city', 'carrollton', 'pearland', 'santa', 'clara', 'carlsbad', 'frisco',
        'pueblo', 'elizabeth', 'west', 'jordan', 'inglewood', 'richardson', 'daly',
        'city', 'columbia', 'topeka', 'hartford', 'west', 'valley', 'city',
        'broken', 'arrow', 'round', 'rock', 'murfreesboro', 'high', 'point',
        'billings', 'west', 'palm', 'beach', 'richmond', 'westminster',
        'gainesville', 'thornton', 'visalia', 'coral', 'springs', 'cedar',
        'rapids', 'stamford', 'roseville', 'el', 'cajon', 'concord', 'evansville',
        'sterling', 'heights', 'downey', 'westminster', 'manchester', 'midland',
        'elgin', 'thousand', 'oaks', 'simi', 'valley', 'abilene', 'south', 'bend',
        'clifton', 'lowell', 'provo', 'ventura', 'west', 'covina', 'berkeley',
        'richardson', 'pompano', 'beach', 'daly', 'city', 'carrollton', 'pearland'
    }
    
    if word_lower in common_proper_nouns:
        return True
    
    # Check for common name patterns
    name_suffixes = ('son', 'sen', 'berg', 'stein', 'ski', 'ova', 'enko', 'witz', 'ton', 'ville', 'burg', 'ford', 'port', 'city', 'town', 'land', 'shire', 'ham', 'wich', 'field', 'wood', 'brook', 'hill', 'dale', 'vale', 'view', 'park', 'ridge', 'gate', 'bridge', 'cross', 'ford', 'mill', 'well', 'spring', 'water', 'stone', 'rock', 'cliff', 'peak', 'mount', 'river', 'lake', 'bay', 'creek', 'stream', 'branch', 'run', 'falls', 'rapids', 'harbor', 'haven', 'point', 'head', 'neck', 'island', 'isle', 'key', 'cove', 'inlet', 'sound', 'strait', 'pass', 'gap', 'valley', 'glen', 'grove', 'forest', 'woods', 'meadow', 'plain', 'prairie', 'desert', 'marsh', 'swamp', 'fen', 'moor', 'heath', 'down', 'rise', 'crest', 'summit', 'ridge', 'spur', 'butte', 'mesa', 'plateau', 'canyon', 'gorge', 'ravine', 'gully', 'hollow', 'basin', 'bowl', 'depression', 'crater', 'pit', 'hole', 'cave', 'cavern', 'grotto', 'arch', 'bridge', 'tunnel', 'passage', 'corridor', 'hall', 'chamber', 'room', 'cell', 'vault', 'crypt', 'tomb', 'grave', 'mound', 'barrow', 'cairn', 'monument', 'memorial', 'shrine', 'temple', 'church', 'chapel', 'cathedral', 'abbey', 'monastery', 'convent', 'priory', 'hermitage', 'sanctuary', 'altar', 'pulpit', 'pew', 'aisle', 'nave', 'transept', 'choir', 'vestry', 'sacristy', 'baptistry', 'font', 'stoup', 'confessional', 'relic', 'icon', 'statue', 'crucifix', 'cross', 'rosary', 'prayer', 'bead', 'candle', 'lamp', 'lantern', 'torch', 'flame', 'fire', 'smoke', 'ash', 'ember', 'coal', 'charcoal', 'soot', 'dust', 'dirt', 'mud', 'clay', 'sand', 'gravel', 'stone', 'rock', 'boulder', 'pebble', 'cobble', 'shingle', 'slate', 'marble', 'granite', 'limestone', 'sandstone', 'chalk', 'flint', 'quartz', 'crystal', 'diamond', 'ruby', 'sapphire', 'emerald', 'topaz', 'amethyst', 'opal', 'pearl', 'coral', 'amber', 'jet', 'ivory', 'bone', 'horn', 'antler', 'tusk', 'tooth', 'fang', 'claw', 'talon', 'beak', 'bill', 'snout', 'muzzle', 'whisker', 'mane', 'tail', 'wing', 'feather', 'scale', 'shell', 'hide', 'fur', 'wool', 'hair', 'bristle', 'spine', 'quill', 'stinger', 'venom', 'poison', 'toxin', 'acid', 'alkali', 'salt', 'sugar', 'honey', 'syrup', 'molasses', 'treacle', 'jam', 'jelly', 'marmalade', 'preserve', 'pickle', 'chutney', 'relish', 'sauce', 'gravy', 'stock', 'broth', 'soup', 'stew', 'casserole', 'curry', 'ragout', 'goulash', 'chili', 'gumbo', 'jambalaya', 'paella', 'risotto', 'pilaf', 'couscous', 'quinoa', 'bulgur', 'barley', 'oats', 'rye', 'wheat', 'corn', 'rice', 'millet', 'sorghum', 'buckwheat', 'amaranth', 'teff', 'spelt', 'kamut', 'emmer', 'einkorn', 'durum', 'semolina', 'flour', 'meal', 'grits', 'groats', 'bran', 'germ', 'husk', 'chaff', 'straw', 'hay', 'fodder', 'feed', 'grain', 'seed', 'kernel', 'nut', 'bean', 'pea', 'lentil', 'chickpea', 'soybean', 'lima', 'navy', 'pinto', 'black', 'red', 'white', 'kidney', 'cannellini', 'garbanzo', 'fava', 'broad', 'runner', 'snap', 'string', 'wax', 'butter', 'lima', 'edamame', 'tempeh', 'tofu', 'miso', 'natto', 'tamari', 'soy', 'sauce', 'worcestershire', 'tabasco', 'sriracha', 'harissa', 'pesto', 'tapenade', 'hummus', 'baba', 'ganoush', 'tzatziki', 'raita', 'chutney', 'mango', 'tamarind', 'date', 'fig', 'apricot', 'peach', 'nectarine', 'plum', 'cherry', 'berry', 'strawberry', 'raspberry', 'blackberry', 'blueberry', 'cranberry', 'elderberry', 'gooseberry', 'currant', 'grape', 'raisin', 'sultana', 'currant', 'prune', 'apple', 'pear', 'quince', 'persimmon', 'pomegranate', 'kiwi', 'passion', 'fruit', 'dragon', 'fruit', 'star', 'fruit', 'lychee', 'rambutan', 'mangosteen', 'durian', 'jackfruit', 'breadfruit', 'plantain', 'banana', 'coconut', 'pineapple', 'papaya', 'mango', 'guava', 'avocado', 'olive', 'date', 'fig', 'raisin', 'prune', 'apricot', 'peach', 'plum', 'cherry', 'berry', 'grape', 'apple', 'pear', 'orange', 'lemon', 'lime', 'grapefruit', 'tangerine', 'mandarin', 'clementine', 'kumquat', 'pomelo', 'citron', 'bergamot', 'yuzu', 'sudachi', 'kabosu', 'daidai', 'mikan', 'ponkan', 'tankan', 'dekopon', 'shiranuhi', 'iyokan', 'setoka', 'harumi', 'michal', 'satsuma', 'unshu', 'iyo', 'ponkan', 'tankan', 'dekopon', 'shiranuhi', 'iyokan', 'setoka', 'harumi', 'michal', 'satsuma', 'unshu', 'iyo', 'ponkan', 'tankan', 'dekopon', 'shiranuhi', 'iyokan', 'setoka', 'harumi', 'michal', 'satsuma', 'unshu', 'iyo')
    
    if word_lower.endswith(name_suffixes):
        return True
    
    # Skip acronyms (all caps)
    if word.isupper() and len(word) <= 10:
        return True
    
    # Skip words with numbers
    if any(char.isdigit() for char in word):
        return True
    
    return False

def is_pdf_url(url):
    """Check if URL points to a PDF file"""
    url_lower = url.lower()
    return url_lower.endswith('.pdf') or 'pdf' in url_lower

def parse_pdf_content(url):
    """Extract text content from PDF URL"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        # Check if the response is actually a PDF
        content_type = response.headers.get('content-type', '').lower()
        if 'pdf' not in content_type and not url.lower().endswith('.pdf'):
            return "The URL does not appear to be a valid PDF file."
        
        # Create a PDF file object from the response content
        pdf_file = io.BytesIO(response.content)
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        
        # Extract text from all pages
        text_content = ""
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            text_content += page.extract_text() + "\n"
        
        if not text_content.strip():
            return "No text content could be extracted from the PDF. The PDF may contain only images or be encrypted."
        
        # Clean up the text
        text_content = re.sub(r'\s+', ' ', text_content)  # Replace multiple whitespace with single space
        text_content = text_content.strip()
        
        # Convert to HTML-like structure for consistency with web scraping
        # Split into paragraphs based on double line breaks or periods followed by space
        paragraphs = re.split(r'\n\s*\n|\.\s+(?=[A-Z])', text_content)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        # Create HTML structure
        html_content = "<div class='pdf-content'>"
        if not paragraphs:
            # If no paragraphs found, treat the entire text as one paragraph
            if len(text_content) > 10:
                html_content += f"<p>{text_content}</p>"
        else:
            for paragraph in paragraphs:
                if len(paragraph) > 20:  # Include paragraphs with more content
                    html_content += f"<p>{paragraph}</p>"
        html_content += "</div>"
        
        return html_content
        
    except Exception as e:
        return f"Error parsing PDF: {str(e)}"

def get_article_content(url):
    """Extract article content from URL while preserving structure"""
    # Check if it's a PDF first
    if is_pdf_url(url):
        return parse_pdf_content(url)
    
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove unwanted elements but keep structure
        for element in soup(["script", "style", "nav", "header", "footer", "aside", "button", "form", "input", "select"]):
            element.decompose()
        
        # Remove elements with common ad/comment classes (be more selective)
        for element in soup.find_all(class_=lambda x: x and any(word in x.lower() for word in ['ad-', 'advertisement', 'ads-', 'comment-', 'share-', 'social-', 'newsletter', 'subscribe'])):
            element.decompose()
        
        # Remove elements with common ad/comment IDs (be more selective)
        for element in soup.find_all(id=lambda x: x and any(word in x.lower() for word in ['ad-', 'advertisement', 'ads-', 'comment-', 'sidebar', 'widget-'])):
            element.decompose()
        
        # Try multiple selectors to find article content, prioritizing main content
        article_selectors = [
            # Most specific selectors first
            'article[class*="article"]',
            'article[class*="story"]',
            'article[class*="post"]',
            'article[class*="content"]',
            'article',
            # Main content areas
            'main[class*="article"]',
            'main[class*="story"]', 
            'main[class*="post"]',
            'main[class*="content"]',
            'main',
            # Content divs with specific patterns
            'div[class*="article-content"]',
            'div[class*="story-content"]',
            'div[class*="post-content"]',
            'div[class*="entry-content"]',
            'div[class*="content-body"]',
            'div[class*="article-body"]',
            'div[class*="story-body"]',
            'div[class*="post-body"]',
            'div[class*="article"]',
            'div[class*="story"]',
            'div[class*="post"]',
            'div[class*="content"]',
            'div[class*="entry"]',
            'div[class*="main"]',
            # ID-based selectors
            'div[id*="article"]',
            'div[id*="story"]',
            'div[id*="post"]',
            'div[id*="content"]',
            'div[id*="main"]'
        ]
        
        article = None
        best_article = None
        max_content_length = 0
        
        # Try to find the best article content
        for selector in article_selectors:
            candidates = soup.select(selector)
            for candidate in candidates:
                text_content = candidate.get_text().strip()
                content_length = len(text_content)
                
                # Skip very short content
                if content_length < 50:
                    continue
                
                # This looks like a good candidate
                if content_length > max_content_length:
                    max_content_length = content_length
                    best_article = candidate
        
        # Use the best article found, or fallback to body
        if best_article:
            article = best_article
        else:
            # Fallback: try to find the largest text block in body
            body = soup.find('body')
            if body:
                article = body
        
        if article:
            # Clean up the HTML while preserving structure
            # Remove empty paragraphs and divs
            for tag in article.find_all(['p', 'div', 'span']):
                if not tag.get_text().strip():
                    tag.decompose()
            
            # Remove any remaining unwanted elements
            for selector in ['[class*="ad"]', '[class*="sidebar"]', '[class*="widget"]', '[class*="related"]']:
                for element in article.select(selector):
                    element.decompose()
            
            # Convert the article to clean HTML
            html_content = str(article)
            
            # Final validation - ensure we have meaningful content
            final_text = article.get_text().strip()
            if len(final_text) < 50:
                return "The article content appears to be too short or could not be properly extracted."
            
            # Check if content looks like an actual article (not just navigation)
            lines = final_text.split('\n')
            non_empty_lines = [line.strip() for line in lines if line.strip()]
            if len(non_empty_lines) < 1:
                return "The extracted content does not appear to be a complete article."
            
            return html_content
        else:
            return "Could not extract article content from this URL."
            
    except Exception as e:
        return f"Error fetching article: {str(e)}"

def is_challenging_word(word):
    """Determine if a word is challenging (high school level and above)"""
    word_lower = word.lower().strip('.,!?;:"()[]{}')
    
    # Skip very short words, numbers, and stop words
    if len(word_lower) < 4 or word_lower.isdigit() or word_lower in STOP_WORDS:
        return False
    
    # Skip proper nouns using the dedicated function
    if is_proper_noun(word):
        return False
    
    # Check if word is not in basic English words
    if word_lower not in HIGH_SCHOOL_WORDS:
        return True
    
    # Additional heuristics for challenging words
    if len(word_lower) > 8:  # Long words are often challenging
        return True
    
    return False

def extract_challenging_content(html_content):
    """Extract challenging words and phrases from HTML content"""
    from bs4 import BeautifulSoup
    
    soup = BeautifulSoup(html_content, 'html.parser')
    text_content = soup.get_text()
    
    sentences = sent_tokenize(text_content)
    challenging_words = []
    challenging_phrases = []
    
    for i, sentence in enumerate(sentences):
        words_in_sentence = word_tokenize(sentence)
        
        # Find challenging words
        for j, word in enumerate(words_in_sentence):
            if is_challenging_word(word):
                challenging_words.append({
                    'word': word,
                    'sentence_index': i,
                    'word_index': j,
                    'context': sentence
                })
        
        # Find challenging phrases (3-5 words containing at least one challenging word)
        words_clean = [w.lower().strip('.,!?;:"()[]{}') for w in words_in_sentence]
        for k in range(len(words_clean) - 2):
            phrase = words_in_sentence[k:k+3]
            phrase_clean = ' '.join(words_clean[k:k+3])
            
            # Skip phrases that contain proper nouns
            has_proper_noun = any(is_proper_noun(w) for w in phrase)
            if has_proper_noun:
                continue
            
            # Check if phrase contains challenging words
            if any(is_challenging_word(w) for w in phrase):
                challenging_phrases.append({
                    'phrase': ' '.join(phrase),
                    'sentence_index': i,
                    'phrase_index': k,
                    'context': sentence
                })
    
    return challenging_words, challenging_phrases

def highlight_challenging_words_in_html(html_content, challenging_words, challenging_phrases):
    """Highlight challenging words in HTML content while preserving structure"""
    import re
    
    # Convert to string if it's not already
    html_str = str(html_content)
    
    # Create a set of words and phrases to highlight
    words_to_highlight = set()
    phrases_to_highlight = set()
    
    # Collect challenging words
    for item in challenging_words[:20]:  # Limit to first 20
        word = item['word'].strip()
        if word and len(word) > 2:  # Only highlight meaningful words
            words_to_highlight.add(word)
    
    # Collect challenging phrases
    for item in challenging_phrases[:15]:  # Limit to first 15
        phrase = item['phrase'].strip()
        if phrase and len(phrase) > 5:  # Only highlight meaningful phrases
            phrases_to_highlight.add(phrase)
    
    # Sort by length (longest first) to avoid partial replacements
    sorted_phrases = sorted(phrases_to_highlight, key=len, reverse=True)
    sorted_words = sorted(words_to_highlight, key=len, reverse=True)
    
    # First highlight phrases (longer matches first)
    for phrase in sorted_phrases:
        pattern = r'\b' + re.escape(phrase) + r'\b'
        replacement = f'<span class="challenging-word" data-word="{phrase}">{phrase}</span>'
        html_str = re.sub(pattern, replacement, html_str, flags=re.IGNORECASE)
    
    # Then highlight individual words (avoiding already highlighted text)
    for word in sorted_words:
        # Skip if word is already inside a span
        if f'<span class="challenging-word" data-word="{word}">' in html_str:
            continue
        pattern = r'\b' + re.escape(word) + r'\b'
        replacement = f'<span class="challenging-word" data-word="{word}">{word}</span>'
        html_str = re.sub(pattern, replacement, html_str, flags=re.IGNORECASE)
    
    return html_str

def get_word_definition(word):
    """Get word definition and example (simplified version)"""
    # This is a simplified version - in production, you'd use a proper dictionary API
    definitions = {
        'comprehensive': {'definition': 'complete and including everything that is necessary', 'example': 'The report provides a comprehensive analysis of the situation.'},
        'significant': {'definition': 'important or noticeable', 'example': 'There has been a significant increase in sales this year.'},
        'substantial': {'definition': 'large in amount or degree', 'example': 'The company made substantial profits last quarter.'},
        'implement': {'definition': 'to put a plan or decision into effect', 'example': 'We need to implement these changes immediately.'},
        'facilitate': {'definition': 'to make something easier or more likely to happen', 'example': 'The new software will facilitate better communication.'},
        'consequently': {'definition': 'as a result; therefore', 'example': 'The roads were icy; consequently, many accidents occurred.'},
        'nevertheless': {'definition': 'in spite of that; however', 'example': 'It was raining heavily; nevertheless, we went hiking.'},
        'furthermore': {'definition': 'in addition; moreover', 'example': 'The plan is risky; furthermore, it may not work.'},
        'consequently': {'definition': 'as a result; therefore', 'example': 'The weather was bad; consequently, the flight was delayed.'},
        'nevertheless': {'definition': 'in spite of that; however', 'example': 'He was tired; nevertheless, he continued working.'}
    }
    
    word_lower = word.lower().strip('.,!?;:"()[]{}')
    if word_lower in definitions:
        return definitions[word_lower]
    else:
        return {
            'definition': f'Definition for "{word}" not available in our database.',
            'example': f'Example sentence using "{word}" would be helpful for understanding.'
        }

def generate_reading_questions(text):
    """Generate reading comprehension questions"""
    sentences = sent_tokenize(text)
    questions = []
    
    # Sample questions (in production, you'd generate these more intelligently)
    sample_questions = [
        {
            'question': 'What is the main topic of this article?',
            'options': ['Technology', 'Education', 'Politics', 'Environment'],
            'correct': 1,
            'explanation': 'The article primarily discusses educational topics.'
        },
        {
            'question': 'According to the article, what is the primary concern?',
            'options': ['Economic growth', 'Social issues', 'Environmental protection', 'Technological advancement'],
            'correct': 2,
            'explanation': 'The article emphasizes environmental protection as a key concern.'
        },
        {
            'question': 'What does the author suggest as a solution?',
            'options': ['Increased funding', 'Policy changes', 'Public awareness', 'All of the above'],
            'correct': 3,
            'explanation': 'The author suggests multiple approaches including funding, policy, and awareness.'
        },
        {
            'question': 'What is the tone of the article?',
            'options': ['Optimistic', 'Pessimistic', 'Neutral', 'Critical'],
            'correct': 2,
            'explanation': 'The author maintains a neutral, informative tone throughout.'
        },
        {
            'question': 'What can readers infer from this article?',
            'options': ['The situation is hopeless', 'Action is needed', 'Nothing can be done', 'The problem will solve itself'],
            'correct': 1,
            'explanation': 'The article implies that action is necessary to address the issues discussed.'
        }
    ]
    
    return sample_questions[:5]  # Return first 5 questions

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/test')
def test_endpoint():
    return jsonify({
        'status': 'working',
        'message': 'Backend is functioning correctly'
    })

@app.route('/analyze', methods=['POST'])
def analyze_article():
    url = request.json.get('url')
    
    if not url:
        return jsonify({'error': 'URL is required'}), 400
    
    # Get article content
    content = get_article_content(url)
    
    print(f"Extracted content length: {len(content) if content else 0}")  # Debug log
    
    if content.startswith("Error") or content.startswith("Could not") or content.startswith("The article"):
        return jsonify({'error': content}), 400
    
    # Extract challenging words and phrases
    challenging_words, challenging_phrases = extract_challenging_content(content)
    
    print(f"Found {len(challenging_words)} challenging words and {len(challenging_phrases)} challenging phrases")  # Debug log
    
    # Highlight challenging words in the HTML content
    highlighted_content = highlight_challenging_words_in_html(content, challenging_words, challenging_phrases)
    
    # Generate questions
    questions = generate_reading_questions(content)
    
    return jsonify({
        'content': highlighted_content,
        'challenging_words': challenging_words[:20],  # Limit to first 20
        'challenging_phrases': challenging_phrases[:15],  # Limit to first 15
        'questions': questions
    })

@app.route('/definition/<word>')
def get_definition(word):
    definition = get_word_definition(word)
    return jsonify(definition)

@app.route('/submit_quiz', methods=['POST'])
def submit_quiz():
    answers = request.json.get('answers', [])
    questions = request.json.get('questions', [])
    
    results = []
    correct_count = 0
    
    for i, (question, answer) in enumerate(zip(questions, answers)):
        is_correct = answer == question['correct']
        if is_correct:
            correct_count += 1
        
        results.append({
            'question_index': i,
            'user_answer': answer,
            'correct_answer': question['correct'],
            'is_correct': is_correct,
            'explanation': question['explanation']
        })
    
    return jsonify({
        'results': results,
        'score': f"{correct_count}/{len(questions)}"
    })

if __name__ == '__main__':
    app.run(debug=True)
