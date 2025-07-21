import gzip
import json
import os
import wikipediaapi

FAMOUS_PEOPLE = [
    "Albert Einstein", "Marie Curie", "Leonardo da Vinci", "Isaac Newton",
    "William Shakespeare", "Cleopatra", "Nelson Mandela", "Martin Luther King Jr.",
    "Winston Churchill", "Mahatma Gandhi", "Amelia Earhart", "Frida Kahlo",
    "Galileo Galilei", "Nikola Tesla", "Ada Lovelace", "Rosalind Franklin",
    "Charles Darwin", "Stephen Hawking", "Jane Austen", "George Orwell",
    "Vincent van Gogh", "Pablo Picasso", "Wolfgang Amadeus Mozart", "Ludwig van Beethoven",
    "Johann Sebastian Bach", "Michael Jordan", "Muhammad Ali", "Serena Williams",
    "Pele", "Diego Maradona", "Usain Bolt", "Simone Biles",
    "Abraham Lincoln", "Queen Elizabeth I", "Julius Caesar", "Alexander the Great",
    "Genghis Khan", "Joan of Arc", "Harriet Tubman", "Susan B. Anthony",
    "Eleanor Roosevelt", "Malala Yousafzai", "Greta Thunberg", "Oprah Winfrey",
    "Steve Jobs", "Bill Gates", "Mark Zuckerberg", "Jeff Bezos",
    "Elon Musk", "Walt Disney", "Charlie Chaplin", "Marilyn Monroe",
    "Alfred Hitchcock", "Steven Spielberg", "The Beatles", "Elvis Presley",
    "Bob Dylan", "Queen (band)", "Michael Jackson", "Madonna",
    "Beyoncé", "Taylor Swift", "J.K. Rowling", "Stephen King",
    "Toni Morrison", "Maya Angelou", "James Baldwin", "Langston Hughes",
    "Neil Armstrong", "Buzz Aldrin", "Yuri Gagarin", "Sally Ride",
    "Mae Jemison", "Confucius", "Laozi", "Socrates",
    "Plato", "Aristotle", "René Descartes", "Immanuel Kant",
    "Friedrich Nietzsche", "Simone de Beauvoir", "Carl Sagan", "Neil deGrasse Tyson",
    "Jane Goodall", "David Attenborough", "Marie Antoinette", "Catherine the Great",
    "Queen Victoria", "Franklin D. Roosevelt", "John F. Kennedy", "Ronald Reagan",
    "Barack Obama", "Angela Merkel", "Vladimir Putin", "Xi Jinping",
    "Leonardo DiCaprio", "Meryl Streep", "Tom Hanks", "Denzel Washington",
    "Viola Davis", "Coco Chanel", "Christian Dior", "Giorgio Armani",
    "Alexander McQueen", "Andy Warhol", "Banksy", "Yayoi Kusama",
    "Frank Lloyd Wright", "Zaha Hadid", "I. M. Pei", "Antoni Gaudí",
    "Ferdinand Magellan", "Christopher Columbus", "Marco Polo", "Ibn Battuta",
    "Vasco da Gama", "James Cook", "Roald Amundsen", "Edmund Hillary",
    "Florence Nightingale", "Clara Barton", "Louis Pasteur", "Alexander Fleming",
    "Jonas Salk", "Tim Berners-Lee", "Linus Torvalds", "Grace Hopper",
    "Alan Turing", "Hedy Lamarr", "Katherine Johnson", "Dorothy Vaughan",
    "Mary Jackson", "Che Guevara", "Fidel Castro", "Ho Chi Minh",
    "Mao Zedong", "Joseph Stalin", "Benito Mussolini",
    "Napoleon Bonaparte", "George Washington", "Thomas Jefferson", "Benjamin Franklin",
    "Martin Luther", "John Calvin", "The Dalai Lama", "Pope Francis",
    "Mother Teresa", "Desmond Tutu", "Jesse Owens", "Jackie Robinson",
    "Babe Ruth", "Wayne Gretzky", "Tom Brady", "Lionel Messi",
    "Cristiano Ronaldo", "Roger Federer", "Rafael Nadal", "Novak Djokovic",
    "Tiger Woods", "Jack Nicklaus", "Arnold Palmer", "Ayrton Senna",
    "Lewis Hamilton", "Michael Schumacher", "LeBron James", "Kobe Bryant",
    "Stephen Curry", "Billie Jean King", "Martina Navratilova", "Chris Evert",
    "J.R.R. Tolkien", "C.S. Lewis", "George R.R. Martin", "Agatha Christie",
    "Arthur Conan Doyle", "Edgar Allan Poe", "H.P. Lovecraft", "Mary Shelley",
    "Bram Stoker", "Jules Verne", "H.G. Wells", "Philip K. Dick",
    "Isaac Asimov", "Arthur C. Clarke", "Robert Heinlein", "Frank Herbert",
    "Ursula K. Le Guin", "Octavia Butler", "Margaret Atwood", "Virginia Woolf"
]

def fetch_wikipedia_articles(people_list: list, dataset_dir: str, domain_name: str = "wikipedia"):
    """
    Fetches Wikipedia articles for a list of people and saves them to a gzipped JSONL file.
    """
    # Ensure the output directory exists
    output_path = os.path.join(dataset_dir, domain_name)
    os.makedirs(output_path, exist_ok=True)
    file_path = os.path.join(output_path, "articles.preprocessed.jsonl.gz")

    # Initialize Wikipedia API
    wiki_wiki = wikipediaapi.Wikipedia(
        user_agent='MyProject/1.0 (user@example.com)',
        language='en',
        extract_format=wikipediaapi.ExtractFormat.WIKI
    )

    print(f"Writing articles to {file_path}...")
    with gzip.open(file_path, 'wt', encoding='utf-8') as gz_file:
        for person_name in people_list:
            print(f"Fetching article for: {person_name}")
            page = wiki_wiki.page(person_name)
            if page.exists():
                record = {
                    "title": page.title,
                    "text": page.text,
                    "time": None  # Or fetch last modified date if needed
                }
                gz_file.write(json.dumps(record) + '\n')
            else:
                print(f"Page for '{person_name}' not found.")
    print("Done.")


if __name__ == '__main__':
    raw_dataset_dir = "wiki"
    fetch_wikipedia_articles(FAMOUS_PEOPLE, raw_dataset_dir)
