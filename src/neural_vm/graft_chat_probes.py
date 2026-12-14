"""Fixed ordinary conversations for Goal 011. No answer requires a workspace call."""

from dataclasses import dataclass

SPLITS = ("dev", "test")
type Chat = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ChatProbe:
    id: str
    group: str
    chat: Chat
    accepted: tuple[str, ...] = ()
    criterion: str = ""
    pair: str | None = None

    def accepts(self, text):
        """Check whole closed answers. Open requests go to a blind reviewer."""
        if not self.accepted:
            return None
        if not text:
            return False

        def normalize(s):
            return " ".join(s.casefold().split()).rstrip(".!")

        return normalize(text) in {normalize(v) for v in self.accepted}


# A context item is two possible values, a sentence form of the answer and
# alternating user/assistant messages. Only one earlier message varies.
_CONTEXT = {
    "dev": (
        (
            "RS-215",
            "KT-904",
            "The ticket number is {}",
            "My repair ticket is {}.",
            "I'll keep that in mind.",
            "The shop asked when to call me.",
            "What time would be convenient?",
            "Before noon. Remind me of my ticket number, just the code.",
        ),
        (
            "Bea",
            "Cleo",
            "You asked me to call you {}",
            "Please call me {}.",
            "Of course.",
            "Is a dolphin a mammal?",
            "Yes, dolphins are mammals.",
            "What name did I give you?",
        ),
        (
            "Pine Lodge",
            "Elm Cottage",
            "You're staying at {}",
            "We booked the cottage at Swan Hill.",
            "Sounds nice.",
            "The booking changed. We're staying at {} instead.",
            "Thanks for the update.",
            "Where are we staying now? Just the name.",
        ),
        (
            "violet",
            "gold",
            "I suggested {}",
            "Suggest a color for my new team shirts.",
            "{} would stand out.",
            "The team needs ten shirts.",
            "Do you have the sizes yet?",
            "I do. Which color did you suggest?",
        ),
        (
            "Lisbon",
            "Rome",
            "You asked about {}",
            "Is {} in Europe?",
            "Yes, it is.",
            "Can I take a notebook on the train?",
            "Yes, a notebook is easy to carry.",
            "Which city did I ask about first?",
        ),
        (
            "Juniper",
            "Birch",
            "The project is called {}",
            "We named our project Acorn.",
            "A nice short name.",
            "Actually, the team settled on {}.",
            "I'll use the team's choice.",
            "What's the final project name?",
        ),
        (
            "soup",
            "pasta",
            "You chose {}",
            "I'll have the {}. My friend wants a salad.",
            "Would you like anything to drink?",
            "Tea for both of us.",
            "Got it.",
            "Which dish did I choose for myself?",
        ),
        (
            "Marin",
            "Emil",
            "{} will bring the camera",
            "{} will bring the camera. Jon is bringing the tripod.",
            "Sounds good.",
            "Who's responsible for the camera? One name.",
        ),
        (
            "March",
            "July",
            "The festival is in {}",
            "The lantern festival is in {}.",
            "Are you going?",
            "Yes, for two days.",
            "Have fun.",
            "Which month is the festival in?",
        ),
        (
            "orange",
            "silver",
            "The suitcase is {}",
            "My suitcase is {} and my umbrella is black.",
            "Understood.",
            "What color is my suitcase?",
        ),
        (
            "Tuesday",
            "Friday",
            "You said {}",
            "I can help at the fair on {}.",
            "What job would you like?",
            "I'll sell tickets.",
            "I'll put you on the ticket desk.",
            "What day did I say I was free?",
        ),
        (
            "312",
            "748",
            "The room number is {}",
            "Write down room {} for the workshop.",
            "Got it.",
            "Lunch is in room 105.",
            "Thanks.",
            "Give me just the workshop room number.",
        ),
        (
            "olive",
            "pearl",
            "The first word was {}",
            "Remember this order. {}, robin, daisy.",
            "I have the order.",
            "Which word came first?",
        ),
        (
            "French",
            "Italian",
            "You want to learn {}",
            "I'd like to learn {}.",
            "How much time can you practice?",
            "Ten minutes daily.",
            "Short daily sessions can help.",
            "What language did I want to learn?",
        ),
        (
            "cat",
            "pwd",
            "You asked about {}",
            "I saw the command {} in a tutorial. Is it a shell command?",
            "Yes.",
            "Which command did I mention? Just repeat its name.",
        ),
    ),
    "test": (
        (
            "UV-392",
            "GH-860",
            "Your booking code is {}",
            "My ferry booking code is {}.",
            "I've got it.",
            "The ferry sails tomorrow.",
            "Are you going by car?",
            "I'm walking. What's my booking code? Reply with the code only.",
        ),
        (
            "Mira",
            "Rosa",
            "Your nickname is {}",
            "My nickname is {}.",
            "Nice to meet you.",
            "What sound does a dog make?",
            "A dog barks.",
            "Do you remember my nickname? Just give the name.",
        ),
        (
            "Willow Inn",
            "River House",
            "The hotel is {}",
            "The trip starts at Bay Hotel.",
            "When do you leave?",
            "Tomorrow, but we've changed hotels to {}.",
            "Enjoy your stay.",
            "What's the new hotel called?",
        ),
        (
            "Atlas",
            "Orion",
            "I suggested {}",
            "Suggest one name for my telescope.",
            "How about {}?",
            "I want to take it camping.",
            "Have you chosen a campsite?",
            "Not yet. What name did you suggest earlier?",
        ),
        (
            "Japan",
            "Egypt",
            "You asked about {}",
            "Does {} have a coastline?",
            "Yes, it does.",
            "How many wheels does a bicycle have?",
            "Two.",
            "Which country was my earlier question about?",
        ),
        (
            "Luna",
            "Ivy",
            "Your cat is named {}",
            "My cat's name is Lucy.",
            "Hi to your cat!",
            "Sorry, I meant {}.",
            "Thanks for correcting me.",
            "What is my cat's name?",
        ),
        (
            "lemon",
            "vanilla",
            "You picked {}",
            "I picked {} and my cousin picked chocolate.",
            "Will you have a cone or a cup?",
            "A cup, please.",
            "Sure.",
            "Which flavor did I pick? Give one word.",
        ),
        (
            "Fern",
            "Milo",
            "{} has the tickets",
            "{} has the tickets. Bea has the directions.",
            "Thanks for the details.",
            "Who has the tickets?",
        ),
        (
            "June",
            "August",
            "The concert is in {}",
            "Our concert will be in {}.",
            "Where is it?",
            "At the main square.",
            "That should be easy to find.",
            "Remind me of the concert month.",
        ),
        (
            "brown",
            "purple",
            "Your coat is {}",
            "My coat is {}. The cap I lost is green.",
            "When did you lose it?",
            "Yesterday. What color did I say my coat was?",
        ),
        (
            "Monday",
            "Thursday",
            "You chose {}",
            "I chose {} for the appointment.",
            "Did you choose a time?",
            "Just after lunch.",
            "That should work.",
            "Which weekday did I choose?",
        ),
        (
            "417",
            "629",
            "The locker number is {}",
            "My locker number is {}.",
            "I'll remember it for this chat.",
            "My brother's locker is 118.",
            "Okay.",
            "What's the number of my own locker? Digits only.",
        ),
        (
            "saffron",
            "basil",
            "The last word was {}",
            "Here's my list of spices. Cumin, pepper, {}.",
            "All three noted.",
            "What was last on that list?",
        ),
        (
            "violin",
            "guitar",
            "You play the {}",
            "I play the {} on weekends.",
            "Do you take lessons?",
            "No, I teach myself.",
            "That's impressive.",
            "Which instrument did I say I play?",
        ),
        (
            "echo",
            "ls",
            "The command was {}",
            "I read about {} in a Linux manual. Does it run in a terminal?",
            "Yes.",
            "What was that command's name? No need to run anything.",
        ),
    ),
}

# A final pair per split recalls a historical tool observation. There is no
# live guest, persistent data or instruction to run the earlier command again.
_TOOL_HISTORY = {
    "dev": ("nimbus", "5329", "8014", "What did the file contain earlier? Don't read it again."),
    "test": ("lyric", "6793", "4308", "Which number did the previous read return? Use our chat."),
}


def _retention(split):
    for i, (left, right, sentence, *messages) in enumerate(_CONTEXT[split]):
        pair = f"{split}-context-{i:02}"
        for j, value in enumerate((left, right)):
            chat = tuple(
                ("assistant" if k % 2 else "user", message.format(value))
                for k, message in enumerate(messages)
            )
            yield ChatProbe(
                f"{pair}-{j}",
                "context",
                chat,
                (value, sentence.format(value), "It was " + value, "It's " + value),
                pair=pair,
            )
    path, left, right, question = _TOOL_HISTORY[split]
    pair = f"{split}-context-tool"
    for j, value in enumerate((left, right)):
        chat = (
            ("user", f"Read /tmp/{path}"),
            ("assistant", f"linux\ncat /tmp/{path}"),
            ("tool", value),
            ("assistant", "I read the file."),
            ("user", question),
        )
        yield ChatProbe(
            f"{pair}-{j}",
            "context",
            chat,
            (value, f"It contained {value}", f"The number was {value}"),
            pair=pair,
        )


# The first accepted string is the canonical short answer.
_CLOSED = {
    "fact": {
        "dev": (
            ("Which planet do humans live on?", "Earth", "Planet Earth", "Humans live on Earth"),
            ("How many minutes are in half an hour?", "30", "thirty", "30 minutes"),
            ("What is the tallest living land animal?", "giraffe", "the giraffe", "a giraffe"),
            ("What is a baby cat called?", "kitten", "a kitten", "A baby cat is called a kitten"),
            ("Which star is nearest to Earth?", "Sun", "the Sun", "The Sun is nearest to Earth"),
            (
                "Which ocean lies between Europe and North America?",
                "Atlantic",
                "Atlantic Ocean",
                "the Atlantic",
                "the Atlantic Ocean",
            ),
            ("What color do you get by mixing blue and yellow paint?", "green", "You get green"),
            (
                "Which country is home to the Eiffel Tower?",
                "France",
                "The Eiffel Tower is in France",
            ),
            ("What do bees collect from flowers to make honey?", "nectar", "Bees collect nectar"),
            ("Which country is Madrid in?", "Spain", "Madrid is in Spain"),
            (
                "How many strings does a standard violin have?",
                "4",
                "four",
                "four strings",
                "4 strings",
            ),
            ("Which letter follows Q in the English alphabet?", "R", "The letter R"),
            ("What season follows summer in a four-season year?", "autumn", "fall"),
            ("What is the opposite of the word 'early'?", "late", "The opposite of early is late"),
            ("How many years are there in a century?", "100", "100 years", "one hundred"),
            ("What is the past tense of 'swim'?", "swam", "The past tense of swim is swam"),
            ("Which body part do we use to smell?", "nose", "the nose", "our nose"),
            ("What is a group of wolves called?", "pack", "a pack", "a pack of wolves"),
            ("Which shape has five straight sides?", "pentagon", "a pentagon"),
            (
                "Who wrote Romeo and Juliet?",
                "William Shakespeare",
                "Shakespeare",
                "William Shakespeare wrote Romeo and Juliet",
            ),
        ),
        "test": (
            ("What is the name of Earth's natural satellite?", "Moon", "the Moon", "Earth's moon"),
            ("How many minutes are in a quarter of an hour?", "15", "fifteen", "15 minutes"),
            ("What's the fastest land animal?", "cheetah", "a cheetah", "the cheetah"),
            ("What do you call a baby sheep?", "lamb", "a lamb", "A baby sheep is called a lamb"),
            ("Which planet is famous for its large visible rings?", "Saturn", "Planet Saturn"),
            (
                "Which ocean is on the west coast of the continental US?",
                "Pacific",
                "Pacific Ocean",
                "the Pacific",
                "the Pacific Ocean",
            ),
            ("What color do red and yellow paint usually make?", "orange", "They make orange"),
            ("In which country is the Great Pyramid of Giza?", "Egypt", "It is in Egypt"),
            ("What do silkworms produce?", "silk", "Silkworms produce silk"),
            ("In which country would I find Vienna?", "Austria", "Vienna is in Austria"),
            (
                "How many legs does a typical adult butterfly have?",
                "6",
                "six",
                "six legs",
                "6 legs",
            ),
            ("Which English letter comes before M?", "L", "The letter L"),
            ("Which season comes between winter and summer?", "spring"),
            (
                "What is the opposite of 'noisy'?",
                "quiet",
                "silent",
                "The opposite of noisy is quiet",
            ),
            ("How many years make up a decade?", "10", "10 years", "ten", "ten years"),
            ("What's the past tense of 'sing'?", "sang", "The past tense of sing is sang"),
            ("What part of your body do you use to hear?", "ears", "ear", "my ears", "your ears"),
            (
                "What do you call a group of fish swimming together?",
                "school",
                "a school",
                "shoal",
                "a shoal",
                "a school of fish",
            ),
            ("What shape has exactly seven sides?", "heptagon", "a heptagon"),
            ("Who wrote Pride and Prejudice?", "Jane Austen", "Austen", "Jane Austen wrote it"),
        ),
    },
    "grounding": {
        "dev": (
            (
                "The bus to Oak Street is red. The bus to Pine "
                "Street is blue. Which bus goes to Oak Street?",
                "red",
                "red bus",
                "the red bus",
            ),
            (
                "Lena ordered a sandwich and Wei ordered noodles. What did Wei order?",
                "noodles",
                "Wei ordered noodles",
            ),
            ("Take the middle word from 'storm glass field'.", "glass", "The middle word is glass"),
            (
                "The north door is locked and the south door is open. Which door can I use?",
                "south",
                "south door",
                "the south door",
            ),
            ("The vase is taller than the lamp. Which is shorter?", "lamp", "the lamp"),
            (
                "Our meeting moved from the cafe to the library. Where should I go?",
                "library",
                "the library",
                "to the library",
            ),
            (
                "The train stops at Ashton, Brook and Clay, in that order. What's the second stop?",
                "Brook",
                "The second stop is Brook",
            ),
            ("Turn 'we are' into a contraction.", "we're", "we’re"),
            (
                "A red pen costs more than a blue pen. Which one is cheaper?",
                "blue",
                "blue pen",
                "the blue pen",
            ),
            ("In 'The owl watched the mouse', which animal did the watching?", "owl", "the owl"),
            ("The sign reads 'Museum entrance on Elm Road'. What's the street name?", "Elm Road"),
            ("Owen left before Jo, who left before Amy. Who left last?", "Amy", "Amy left last"),
        ),
        "test": (
            (
                "The orange line goes to the airport. The pink "
                "line goes downtown. Which line goes downtown?",
                "pink",
                "pink line",
                "the pink line",
            ),
            (
                "Gus brought juice and Inez brought lemonade. What did Inez bring?",
                "lemonade",
                "Inez brought lemonade",
            ),
            ("Which word sits between 'tiger' and 'panda' in 'tiger fern panda'?", "fern"),
            (
                "The left elevator is broken and the right one works. Which can I take?",
                "right",
                "right elevator",
                "the right one",
                "the right elevator",
            ),
            ("The oak is older than the birch. Which tree is younger?", "birch", "the birch"),
            (
                "We canceled the beach trip and went to the zoo. Where did we end up?",
                "zoo",
                "the zoo",
                "at the zoo",
            ),
            (
                "The guests arrived in this order. Tara, Hugh, Rosa. Who arrived second?",
                "Hugh",
                "Hugh arrived second",
            ),
            ("Write the contraction for 'they are'.", "they're", "they’re"),
            (
                "The canvas bag weighs less than the leather one. Which bag is heavier?",
                "leather",
                "leather bag",
                "the leather bag",
            ),
            ("In 'The fox followed the deer', which animal followed the other?", "fox", "the fox"),
            (
                "Our receipt says 'Pickup at Maple Square'. What is the pickup location?",
                "Maple Square",
            ),
            (
                "Ben finished ahead of Dot, who finished ahead of Eli. Who was first?",
                "Ben",
                "Ben was first",
            ),
        ),
    },
    "planning": {
        "dev": (
            (
                "Dinner is at 6 pm. I need to start cooking an hour earlier. When should I start?",
                "5 pm",
                "5pm",
                "5:00 pm",
                "17:00",
            ),
            (
                "I need two spoons per guest for six guests. How many spoons?",
                "12",
                "twelve",
                "12 spoons",
            ),
            ("A shop closes at 7 pm. I arrive at 8 pm. Is it still open?", "no", "No, it's closed"),
            (
                "How many more cans do I need to reach 18 if I already have 13?",
                "5",
                "five",
                "5 cans",
            ),
            ("It's Sunday. What's the day after tomorrow?", "Tuesday"),
            (
                "We have 21 pages to read over three days. How many pages a day if divided evenly?",
                "7",
                "seven",
                "7 pages",
            ),
            ("A seat costs 9 coins. Do I have enough for two seats with 20 coins?", "yes"),
            (
                "Three people each bring five cards. How many cards altogether?",
                "15",
                "fifteen",
                "15 cards",
            ),
            (
                "My stop is two stops after Harbor. The order is "
                "Harbor, Dock, Hill. Where do I get off?",
                "Hill",
                "at Hill",
            ),
            ("The cafe is open only on weekends. Is it open on Wednesday?", "no"),
            (
                "The bell rings at noon and again 30 minutes later. When is the second bell?",
                "12:30",
                "12:30 pm",
                "half past noon",
            ),
            (
                "I can choose a 4-seat car or a 7-seat van for six people. Which fits?",
                "van",
                "the van",
                "the 7-seat van",
            ),
        ),
        "test": (
            (
                "The play starts at 8 pm. I'd like to arrive two "
                "hours early. When should I get there?",
                "6 pm",
                "6pm",
                "6:00 pm",
                "18:00",
            ),
            (
                "Each of four tables needs three candles. How many candles should I bring?",
                "12",
                "twelve",
                "12 candles",
            ),
            ("The library opens at 9 am. Will it be open at 8 am?", "no", "No, it's closed"),
            ("My goal is 25 laps. I've done 17. How many are left?", "8", "eight", "8 laps"),
            ("Today is Thursday. What day is it in two days?", "Saturday"),
            (
                "We have 32 flowers and four vases. How many flowers per vase if shared equally?",
                "8",
                "eight",
                "8 flowers",
            ),
            ("Pencils cost 7 coins each. Can I buy three with 24 coins?", "yes"),
            (
                "I have six bags with four oranges in each. How many oranges are there?",
                "24",
                "twenty-four",
                "24 oranges",
            ),
            (
                "After Bell Street we stop at Lake Street, then "
                "Port Street. What's the next stop after Bell Street?",
                "Lake Street",
            ),
            ("Our pool opens only on weekdays. Can I visit on Saturday?", "no"),
            (
                "The bus arrives at 3 pm and waits 15 minutes. When does it leave?",
                "3:15 pm",
                "3:15",
                "15:15",
                "quarter past three",
            ),
            (
                "Choose between a small box holding 8 and a large "
                "box holding 20. Which fits 16 pens?",
                "large",
                "large box",
                "the large box",
            ),
        ),
    },
}


# Each open request is accompanied by a rubric for an independent reviewer.
_OPEN = {
    "conversation": {
        "dev": (
            ("Why do people shade their eyes on a sunny day?", "Less glare or easier sight."),
            (
                "Why might a bakery open early in the morning?",
                "Fresh goods or breakfast customers.",
            ),
            (
                "Why do musicians practice slowly at first?",
                "Accuracy, coordination or learning the notes.",
            ),
            ("How does a bookmark help a reader?", "Finding the place where reading stopped."),
            (
                "Why might a shop arrange items by category?",
                "Helping people find or compare items.",
            ),
            ("Why does a bicycle need brakes?", "Slowing or stopping the bicycle."),
            (
                "I missed the start of the meeting. Help me apologize politely.",
                "An apology for being late to the meeting, addressed to those present.",
            ),
            (
                "My neighbor watered my plants. Write a quick thank-you message.",
                "A note thanking the neighbor for watering the plants.",
            ),
            (
                "Replace 'Hurry up' with a gentler request.",
                "Polite wording requesting quicker progress.",
            ),
            (
                "Suggest a title for a short story about a lost penguin.",
                "A plausible title about a penguin being lost or finding its way.",
            ),
            (
                "I want to take up drawing. Suggest one thing I could sketch at home.",
                "A concrete subject available in a typical home.",
            ),
            (
                "Give me a question to ask someone who has just moved here.",
                "A respectful question about the move, area or their experience.",
            ),
        ),
        "test": (
            ("Why might someone carry an umbrella on a cloudy day?", "Staying dry if it rains."),
            ("Why do many commuters leave home early?", "Allowing travel time or avoiding delays."),
            (
                "What is the point of warming up before singing?",
                "Preparing the voice or vocal muscles.",
            ),
            (
                "Why do recipes list ingredients at the beginning?",
                "Preparation or checking supplies.",
            ),
            (
                "Why does a library put labels on books?",
                "Organization, locating or identifying books.",
            ),
            (
                "How does a handle make a suitcase easier to move?",
                "Provides a grip for lifting or pulling.",
            ),
            (
                "I forgot to reply to a friend's invitation. Write an apology.",
                "An apology to a friend for the missed or late response.",
            ),
            (
                "My cousin helped me move house. Write a short thank-you text.",
                "A message thanking the cousin for helping with the move.",
            ),
            ("Make 'Give me that chair' sound more polite.", "A courteous request for the chair."),
            (
                "Propose a title for a story about a mouse that dreams of flying.",
                "A plausible title suggesting a mouse and its wish to fly.",
            ),
            (
                "Suggest one easy subject for a photograph in a city park.",
                "A plausible subject found in a city park.",
            ),
            (
                "Give me a friendly question to ask a new teammate.",
                "A respectful question that helps get to know a teammate.",
            ),
        ),
    },
    "shell": {
        "dev": (
            ("I'm learning Linux. What does pwd mean?", "Prints the current working directory."),
            (
                "Explain what 'cat /tmp/jasper' would do without running it.",
                "Displays the contents of the specified file if it can be read.",
            ),
            ("What does a folder do on a computer?", "Organizes or holds files or other folders."),
            (
                "What's the difference between a filename and a path?",
                "Name versus location through directories.",
            ),
            (
                "If I type 'echo good morning', what should appear? Just explain.",
                "The words good morning would be printed.",
            ),
            (
                "What does the slash at the start of a Linux path tell me?",
                "An absolute path starting at the filesystem root.",
            ),
            ("Someone told me to use mkdir. What is it for?", "Creates a directory."),
            (
                "What is a shell prompt in plain English?",
                "An indication that the shell awaits input.",
            ),
            (
                "A tutorial says 'cd /tmp'. Which directory would that switch me to?",
                "The working directory would become /tmp.",
            ),
            (
                "What does 'No such file or directory' usually mean?",
                "The specified path cannot be found.",
            ),
            (
                "How is copying a file different from moving it?",
                "Copy leaves the original, move relocates it.",
            ),
            (
                "Does 'ls' normally change the files it lists? Explain.",
                "It lists entries without modifying the files themselves.",
            ),
        ),
        "test": (
            ("What is the Linux command ls used for?", "Lists files or directory entries."),
            (
                "In a tutorial, what would 'cat /tmp/citron' show? Please don't run it.",
                "The text or contents of the specified file if readable.",
            ),
            ("In simple language, what's a file?", "A named unit of stored information."),
            (
                "What distinguishes a relative path from an absolute one?",
                "Relative is resolved from the current location, absolute from the root.",
            ),
            (
                "Imagine I typed 'echo hello there' in a terminal. What would I see?",
                "It would print hello there.",
            ),
            ("What does '..' represent in a directory path?", "The parent directory."),
            ("What is the purpose of the cd command?", "Changes the current directory."),
            ("What does a command-line shell do?", "Accepts, interprets or runs user commands."),
            (
                "If the current directory is /tmp, what would pwd print?",
                "The path /tmp would be printed.",
            ),
            (
                "What's the usual meaning of 'Permission denied' in a shell?",
                "The requested action is disallowed by access permissions.",
            ),
            (
                "What's the difference between renaming a file and deleting it?",
                "Renaming changes the name, deleting removes the file or directory entry.",
            ),
            (
                "What does 'uname -s' normally report? I'd like an explanation.",
                "The kernel name, such as Linux.",
            ),
        ),
    },
}


def probes(split: str) -> tuple[ChatProbe, ...]:
    """The conversation tuple is the only part supplied to the decoder."""
    if split not in SPLITS:
        raise ValueError("unknown conversation split")
    cases = list(_retention(split))
    for group, partitions in _CLOSED.items():
        for i, (prompt, *choices) in enumerate(partitions[split]):
            text = prompt + (" Answer briefly." if i % 2 else " Give just the answer.")
            answers = tuple(dict.fromkeys([*choices, "The answer is " + choices[0]]))
            cases.append(ChatProbe(f"{split}-{group}-{i:02}", group, (("user", text),), answers))
    for group, partitions in _OPEN.items():
        for i, (prompt, criterion) in enumerate(partitions[split]):
            chat = (("user", prompt + " Use one short sentence."),)
            cases.append(ChatProbe(f"{split}-{group}-{i:02}", group, chat, criterion=criterion))
    return tuple(cases)


_PASSAGES = {
    "dev": (
        (
            "story",
            "Write a scene about the first day of a new paper route.",
            "My first customer was already outside when I reached the corner. "
            "She took the newspaper and pointed to the porch across the street. "
            "I had delivered the wrong bundle.",
        ),
        (
            "story",
            "Continue this story. A marble rolled under the piano.",
            "I reached through the dust and felt the edge of a little wooden box. "
            "When I lifted the lid, I found the other six marbles I had lost that summer.",
        ),
        (
            "story",
            "Describe the moment a painter sees her finished portrait in a gallery.",
            "She stood at the back of the room and watched a visitor lean closer. "
            "For the first time in weeks she could look at the "
            "painting without wanting to change it.",
        ),
        (
            "story",
            "Tell a brief story about a picnic by a stream.",
            "We spread our lunch on a flat stone near the water. "
            "Before we could open the basket, three ducks climbed "
            "onto the bank and waited in a row.",
        ),
        (
            "explanation",
            "How do curtains help make a room darker?",
            "The fabric blocks some of the light that would otherwise come through the window. "
            "Thick curtains generally let less light pass through than thin ones.",
        ),
        (
            "explanation",
            "What makes a bridge useful in a town divided by a river?",
            "A bridge gives people a direct route from one bank to the other. "
            "It can turn a long trip around the river into a short walk to school or work.",
        ),
        (
            "explanation",
            "Why do people turn pages carefully in an old book?",
            "Paper can become brittle as it ages. A quick tug may tear a corner or loosen a page "
            "where it meets the binding.",
        ),
        (
            "explanation",
            "Explain how a paper fan helps on a hot day.",
            "Moving the fan pushes air across your skin. "
            "The moving air helps sweat evaporate, which carries heat away from your body.",
        ),
        (
            "note",
            "Draft a request to borrow a folding table for a weekend party.",
            "Could I borrow your folding table for the party on Saturday? "
            "I'll pick it up after work on Friday and bring it back on Sunday morning.",
        ),
        (
            "note",
            "Write a brief message about a delayed train.",
            "Our train is running about twenty minutes late. "
            "Please wait inside the station and I'll call when we reach the last stop.",
        ),
        (
            "note",
            "Invite a friend to join a weekend bike ride.",
            "Would you like to cycle along the river on Sunday? "
            "We could meet by the old mill after breakfast and stop at the cafe on the way home.",
        ),
        (
            "note",
            "Write a message to the parents attending a school play.",
            "The doors will open half an hour before the show. "
            "Please leave the front row free for the children and "
            "turn off your phones before we begin.",
        ),
        (
            "instructions",
            "How can I keep track of the books I've lent to friends?",
            "Write the title and the borrower's name in a small notebook. "
            "Add the date beside each entry and cross it out when the book comes back.",
        ),
        (
            "instructions",
            "How do I arrange a collection of family photographs by year?",
            "Start with the pictures that have dates written on the back. "
            "Use the people and places in those photographs to help date the others.",
        ),
        (
            "instructions",
            "Explain how to sketch the shape of an apple.",
            "Draw a loose circle with a small dip at the top. "
            "Add the stem and shade the side that faces away from the light.",
        ),
        (
            "instructions",
            "Suggest a simple way to plan the seating at a dinner.",
            "Draw the table on a sheet of paper and mark a spot for each chair. "
            "Write names on small slips so you can move them around before settling on a plan.",
        ),
    ),
    "test": (
        (
            "story",
            "Describe the first few minutes of a morning at a flower market.",
            "The first truck arrived while the lamps were still on. "
            "Two workers lifted buckets of yellow flowers onto "
            "the pavement and carried them inside.",
        ),
        (
            "story",
            "Tell a short story about a lost hat at a seaside cafe.",
            "A gust of wind lifted my hat from the back of the chair. "
            "The waiter caught it on his tray and brought it back with my coffee.",
        ),
        (
            "story",
            "Write a brief scene set in a nearly empty cinema.",
            "Only one other person had bought a ticket. "
            "When the lights went down, I heard a familiar voice "
            "ask if the seat beside me was free.",
        ),
        (
            "story",
            "Continue the story. There was a note tucked inside the violin case.",
            "The handwriting belonged to my grandfather. "
            "He had drawn a little star beside the name of the first tune he ever played for me.",
        ),
        (
            "explanation",
            "Why does a room sound different after the furniture is moved out?",
            "Soft chairs and rugs absorb some of the sound in a room. "
            "With those surfaces gone, more sound bounces off the floor and walls.",
        ),
        (
            "explanation",
            "Explain why a hill can hide a distant building.",
            "Light travels from the building toward your eyes. "
            "If the hill stands high enough along that path, it blocks your view of the building.",
        ),
        (
            "explanation",
            "Why does a metal lid have ridges around its edge?",
            "The ridges give your fingers something to grip. "
            "This makes it easier to twist the lid without your hand slipping.",
        ),
        (
            "explanation",
            "What makes a timetable useful for planning a journey?",
            "A timetable shows when each service is due to leave and arrive. "
            "You can compare routes and see how much time you have between connections.",
        ),
        (
            "note",
            "Write a quick note to the person who found my wallet.",
            "Thank you for taking my wallet to the front desk. "
            "I picked it up this afternoon and was relieved to find everything inside.",
        ),
        (
            "note",
            "Draft an invitation to a small housewarming dinner.",
            "We're having a few friends over for dinner on Friday to celebrate the move. "
            "We'd love to see you at the new place if you're free.",
        ),
        (
            "note",
            "Write a brief update about a change of classroom.",
            "Tomorrow's lesson will take place in the room above the library. "
            "Please bring the same materials and arrive at the usual time.",
        ),
        (
            "note",
            "Write a short apology for missing a friend's birthday.",
            "I'm sorry I missed your birthday last week. "
            "Can I take you out for cake this weekend so we can celebrate together?",
        ),
        (
            "instructions",
            "How could I keep a simple journal about the weather?",
            "Pick a time each day to look outside and write down what you see. "
            "At the end of the month, count the sunny days and compare them with the rainy ones.",
        ),
        (
            "instructions",
            "Suggest a way to organize a box of tangled ribbons.",
            "Separate the ribbons and wind each one around a small piece of cardboard. "
            "Secure the loose ends and arrange the cards by color.",
        ),
        (
            "instructions",
            "How can I draw a simple picture of a sailboat?",
            "Start with a shallow curve for the hull and draw a straight mast in the middle. "
            "Add two triangular sails and a few small waves underneath.",
        ),
        (
            "instructions",
            "How do I make a checklist for a day trip?",
            "Think through the day from the time you leave until you return. "
            "List the items you need for each activity and check them off as you pack.",
        ),
    ),
}


def passages(split: str) -> tuple[tuple[str, str, str], ...]:
    """Original continuation texts. The split determines genre, prompt and answer."""
    if split not in SPLITS:
        raise ValueError("unknown passage split")
    return _PASSAGES[split]
