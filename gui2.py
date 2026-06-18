import tkinter as tk
from tkinter import ttk, scrolledtext
from PIL import Image, ImageTk, ImageDraw, ImageFilter, ImageColor 
import pandas as pd
import sys, io, re, spacy
from transformers import pipeline

PRIMARY_COLOR = "#10848F"  # Dark Teal
ACCENT_COLOR = "#00C4AA"   # Bright Teal/Aqua
BACKGROUND_COLOR = "#D7EAF7" # Light Gray/Off-White
CARD_COLOR = "#BEECEC"     # Pure White for cards/inputs
TEXT_COLOR = "#1D303A"     # Dark Slate Gray

try:
    flights = pd.read_csv("flights.csv")
    hotels = pd.read_csv("hotels.csv")
    places = pd.read_csv("tourist_places.csv")
except FileNotFoundError:
    print("WARNING: Data files (flights.csv, hotels.csv, tourist_places.csv) not found. Using empty DataFrames.")
    flights = pd.DataFrame(columns=["origin", "destination", "budget_level", "airline", "price", "duration_mins", "stops"])
    hotels = pd.DataFrame(columns=["city", "budget_level", "hotel_name", "rating", "price_per_night"])
    places = pd.DataFrame(columns=["city", "name", "category", "description", "entry_fee", "opening_hours", "best_time_to_visit"])

print("Loading NLP models... (please wait)")
try:
    nlp_spacy = spacy.load("en_core_web_sm")
    ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
except Exception as e:
    print(f"WARNING: NLP models could not be loaded. Error: {e}")
    nlp_spacy = None
    ner = lambda x: []


keyword_to_city = {
    "mountain": "Manali", "hill": "Shimla", "beach": "Goa",
    "heritage": "Jaipur", "temple": "Varanasi", "party": "Goa",
    "nature": "Munnar", "backwater": "Alleppey", "desert": "Jaisalmer"
}

def map_keyword_to_city(text):
    for key, city in keyword_to_city.items():
        if key in text.lower():
            return city
    return None

def extract_travel_details(user_input):
    if nlp_spacy is None or ner is None:
        return "Mumbai", "Delhi", "Medium"
        
    doc = nlp_spacy(user_input)
    entities = ner(user_input)
    cities = [ent["word"].title() for ent in entities if ent["entity_group"] == "LOC"]

    source, destination = None, None
    text = user_input.lower()

    from_match = re.search(r"from\s+([a-zA-Z\s]+?)\s+(to|visit|towards)\s+([a-zA-Z\s]+)", text)
    if from_match:
        source = from_match.group(1).strip().title()
        destination = from_match.group(3).strip().title()

    if not source or not destination:
        visit_match = re.search(r"visit\s+([a-zA-Z\s]+)\s+from\s+([a-zA-Z\s]+)", text)
        if visit_match:
            destination = visit_match.group(1).strip().title()
            source = visit_match.group(2).strip().title()

    if not source:
        for token in doc:
            if token.text.lower() == "in" and token.head.text.lower() == "live":
                for child in token.subtree:
                    if child.text.title() in cities:
                        source = child.text.title()

    if not destination:
        mapped_city = map_keyword_to_city(user_input)
        if mapped_city:
            destination = mapped_city

    if not source and len(cities) >= 1:
        source = cities[0]
    if not destination and len(cities) >= 2:
        destination = cities[1]

    if re.search(r"\blow(\s*budget)?\b|\bcheap\b|\beconomy\b", text):
        budget = "Low"
    elif re.search(r"\bhigh(\s*budget)?\b|\bluxury\b|\bexpensive\b|\bpremium\b", text):
        budget = "High"
    else:
        budget = "Medium"

    return source, destination, budget


def recommend_flights(df, source, destination, budget):
    df = df[
        (df["origin"].str.lower() == source.lower()) &
        (df["destination"].str.lower() == destination.lower()) &
        (df["budget_level"].str.lower() == budget.lower())
    ]
    return df.head(3)

def recommend_hotels(df, city, budget):
    df = df[
        (df["city"].str.lower() == city.lower()) &
        (df["budget_level"].str.lower() == budget.lower())
    ]
    return df.head(3)

def recommend_places(df, city):
    df = df[df["city"].str.lower() == city.lower()]
    return df.head(3)

def estimate_total_cost(flights_df, hotels_df, places_df, days):
    cost = 0
    if not flights_df.empty:
        cost += flights_df["price"].mean()
    if not hotels_df.empty:
        cost += hotels_df["price_per_night"].mean() * days
    if not places_df.empty and "entry_fee" in places_df.columns:
        fees = []
        for f in places_df["entry_fee"]:
            try:
                fee_str = str(f).replace("₹", "").split()[0]
                fees.append(float(fee_str))
            except:
                continue
        if fees:
            cost += sum(fees)
    return round(cost, 2)

def travel_assistant(user_input, selected_budget=None, days=3):
    buffer = io.StringIO()
    sys.stdout = buffer

    print(f"\n  User Input: {user_input}\n")
    source, destination, budget = extract_travel_details(user_input)
    if selected_budget:
        budget = selected_budget
    
    try:
        days = int(days)
    except ValueError:
        days = 3

    print(" Travel Plan Detected:")
    print(f"From: {source or 'Unknown'} → To: {destination or 'Unknown'}")
    print(f"Budget Level: {budget}\n")
    print(" Searching for best travel options...\n")

    flights_rec, hotels_rec, places_rec = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    if source and destination:
        flights_rec = recommend_flights(flights, source, destination, budget)
        if not flights_rec.empty:
            print("Top Flights:")
            for _, f in flights_rec.iterrows():
                print(f" - {f['airline']} | ₹{f['price']} | {f['duration_mins']} mins | Stops: {f['stops']}")
        else:
            print("No flights found for this route.\n")

    if destination:
        hotels_rec = recommend_hotels(hotels, destination, budget)
        if not hotels_rec.empty:
            print("\n Recommended Hotels:")
            for _, h in hotels_rec.iterrows():
                print(f" - {h['hotel_name']} (⭐ {h['rating']}) | ₹{h['price_per_night']}/night")
        else:
            print("No hotels found for this city.\n")

        places_rec = recommend_places(places, destination)
        if not places_rec.empty:
            print("\n Top Attractions:")
            for _, p in places_rec.iterrows():
                print(f" - {p['name']} ({p['category']})")
                print(f"    {str(p['description'])[:60]}...") 
                print(f"    Entry: {p['entry_fee']},  {p['opening_hours']}, Best Time: {p['best_time_to_visit']}")
        else:
            print("No attractions found for this city.\n")

    total_cost = estimate_total_cost(flights_rec, hotels_rec, places_rec, days)
    if total_cost > 0:
        print(f"\n💰 Estimated Total Trip Cost ({days} Days): ₹{total_cost}")
    else:
        print("\n💰 Trip cost estimate unavailable due to missing data.")

    sys.stdout = sys.__stdout__
    return buffer.getvalue()


root = tk.Tk()
root.title("Travel Assistant 🧳")
root.geometry("900x650")
root.configure(bg=BACKGROUND_COLOR)

try:
    bg_image = Image.open("beach.jpeg").resize((900, 650), Image.Resampling.LANCZOS)
    bg_image = bg_image.filter(ImageFilter.GaussianBlur(3))
except FileNotFoundError:
    bg_image = Image.new("RGB", (900, 650), color = '#4DB6AC')
    d = ImageDraw.Draw(bg_image)
    d.text((400,325), "TAJ.jpeg Not Found", fill=(255,255,255))

bg_photo = ImageTk.PhotoImage(bg_image)
tk.Label(root, image=bg_photo).place(x=0, y=0, relwidth=1, relheight=1)

CARD_WIDTH = 780
CARD_HEIGHT = 580

def rounded_rectangle_card(width, height, radius=20, color=CARD_COLOR, alpha=240):
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    
    rgb_color = ImageColor.getrgb(color) 
    fill_color = rgb_color + (alpha,) 
    # --- FIX END ---
    
    draw.rounded_rectangle([(0, 0), (width, height)], radius=radius, fill=fill_color)
    return ImageTk.PhotoImage(img)

card_img_photo = rounded_rectangle_card(CARD_WIDTH, CARD_HEIGHT)
canvas = tk.Canvas(root, width=CARD_WIDTH, height=CARD_HEIGHT, highlightthickness=0, bd=0)
canvas.place(relx=0.5, rely=0.5, anchor="center")
canvas.create_image(0, 0, image=card_img_photo, anchor="nw")

content_frame = tk.Frame(canvas, bg=CARD_COLOR) 
content_frame.place(relx=0.5, rely=0.5, anchor="center", width=CARD_WIDTH - 40, height=CARD_HEIGHT - 40)

tk.Label(content_frame, text="✈️ Travel Planner AI", font=("Roboto", 24, "bold"), fg=PRIMARY_COLOR, bg=CARD_COLOR).pack(pady=(20, 15))

input_grid_frame = tk.Frame(content_frame, bg=CARD_COLOR)
input_grid_frame.pack(pady=10)

style = ttk.Style()
style.theme_use('clam')
style.configure("TCombobox", 
                fieldbackground=CARD_COLOR, 
                background=CARD_COLOR, 
                foreground=TEXT_COLOR, 
                selectbackground=ACCENT_COLOR, 
                selectforeground=CARD_COLOR, 
                borderwidth=1,
                relief="flat",
                padding=8,
                font=("Roboto", 11))
style.map('TCombobox', fieldbackground=[('readonly', CARD_COLOR)])


left_col = tk.Frame(input_grid_frame, bg=CARD_COLOR)
left_col.grid(row=0, column=0, padx=15, pady=10, sticky="n")

tk.Label(left_col, text="Describe Your Trip (e.g., 'From Delhi to Goa for a beach party')", font=("Roboto", 10), fg=TEXT_COLOR, bg=CARD_COLOR, anchor="w").pack(fill='x')
user_entry = tk.Entry(left_col, width=45, font=("Roboto", 12), fg=TEXT_COLOR, bg=CARD_COLOR, insertbackground=PRIMARY_COLOR, bd=1, relief="flat", highlightbackground="#CCCCCC", highlightcolor=PRIMARY_COLOR, highlightthickness=1)
user_entry.insert(0, "I want to visit Jaipur from Mumbai for heritage.")
user_entry.pack(ipady=7, pady=(5, 10))

right_col = tk.Frame(input_grid_frame, bg=CARD_COLOR)
right_col.grid(row=0, column=1, padx=15, pady=10, sticky="n")

budget_frame = tk.Frame(right_col, bg=CARD_COLOR)
budget_frame.pack(fill='x', pady=5)
tk.Label(budget_frame, text="Budget Level:", font=("Roboto", 10), fg=TEXT_COLOR, bg=CARD_COLOR).pack(side='left')
budget_var = tk.StringVar(value="Medium")
budget_menu = ttk.Combobox(budget_frame, textvariable=budget_var, values=["Low", "Medium", "High"], width=10, state="readonly")
budget_menu.pack(side='right', ipady=2)

days_frame = tk.Frame(right_col, bg=CARD_COLOR)
days_frame.pack(fill='x', pady=5)
tk.Label(days_frame, text="Trip Duration (Days):", font=("Roboto", 10), fg=TEXT_COLOR, bg=CARD_COLOR).pack(side='left')
days_entry = tk.Entry(days_frame, width=5, font=("Roboto", 12), fg=TEXT_COLOR, bg=CARD_COLOR, insertbackground=PRIMARY_COLOR, bd=1, relief="flat", highlightbackground="#CCCCCC", highlightcolor=PRIMARY_COLOR, highlightthickness=1)
days_entry.insert(0, "3")
days_entry.pack(side='right', ipady=2)

def run_travel_assistant():
    user_input = user_entry.get()
    selected_budget = budget_var.get()
    days = days_entry.get()
    try:
        days = int(days)
    except ValueError:
        days = 3 

    output_text.delete(1.0, tk.END)
    output_text.insert(tk.END, "Analyzing trip request and generating recommendations...\n", "info")
    root.update_idletasks() 
    
    result = travel_assistant(user_input, selected_budget, days)
    output_text.delete(1.0, tk.END)
    
    output_text.tag_config("title", foreground=ACCENT_COLOR, font=("Courier", 10, "bold"))
    output_text.tag_config("info", foreground="#607D8B")
    output_text.tag_config("flight", foreground=PRIMARY_COLOR, font=("Courier", 10, "bold"))
    output_text.tag_config("hotel", foreground="#FF9800")
    output_text.tag_config("place", foreground="#4CAF50")
    
    lines = result.split('\n')
    for line in lines:
        tag = None
        
        if "Travel Plan Detected" in line or "Searching for best" in line:
            tag = "info"
        elif "Top Flights:" in line or "✈️" in line:
            tag = "title"
        elif "Recommended Hotels:" in line or "🏨" in line:
            tag = "title"
        elif "Top Attractions:" in line or "🎡" in line:
            tag = "title"
        elif "Estimated Total Trip Cost" in line or "💰" in line:
            tag = "title"
        elif " - " in line:
           
            try:
                prev_line = lines[lines.index(line) - 1]
                if "✈️" in prev_line or "Flights:" in prev_line:
                    tag = "flight"
                elif "🏨" in prev_line or "Hotels:" in prev_line:
                    tag = "hotel"
                elif "🎡" in prev_line or "Attractions:" in prev_line:
                    tag = "place"
            except IndexError:
                pass
            
        output_text.insert(tk.END, line + '\n', tag)


style.configure("TButton", 
                foreground=CARD_COLOR, 
                background=ACCENT_COLOR, 
                font=("Roboto", 14, "bold"),
                relief="flat",
                padding=10)
style.map("TButton", 
          background=[('active', PRIMARY_COLOR)])


run_button = ttk.Button(content_frame, text="Plan My Trip Now →", command=run_travel_assistant, style="TButton")
run_button.pack(pady=15, ipadx=20)


tk.Label(content_frame, text="Generated Travel Plan", font=("Roboto", 12, "bold"), fg=TEXT_COLOR, bg=CARD_COLOR, anchor="w").pack(fill='x', padx=20, pady=(10, 5))

output_text = scrolledtext.ScrolledText(content_frame, wrap=tk.WORD, width=75, height=12, font=("Courier", 10),
                                        bg="#EFEFEF", fg="#111111", insertbackground=PRIMARY_COLOR, relief="flat", bd=0, highlightbackground="#CCCCCC", highlightcolor=PRIMARY_COLOR, highlightthickness=1)
output_text.pack(padx=20, pady=(0, 20), fill="both", expand=True)
output_text.insert(tk.END, "Welcome to the Travel Assistant! Enter your destination and preferences above and click 'Plan My Trip Now' to get started.")


root.mainloop()