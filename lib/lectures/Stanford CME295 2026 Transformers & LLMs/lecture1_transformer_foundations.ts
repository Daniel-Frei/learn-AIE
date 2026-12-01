import type { Question } from "../../quiz";
import { referenceQuestion } from "../../questionReferences";
import { stanfordCME295Lecture1Questions } from "../Stanford CME295 Transformers & LLMs/lecture1_transformer";

export const stanfordCME2952026Lecture1Questions: Question[] = [
  // Tokenization and special tokens. Slides 24–31 and the spoken BPE walkthrough.
  {
    id: "cme295-2026-lect1-q068",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "A tokenizer splits “A cute teddy bear is reading.” into [A, cute, teddy bear, is, reading, .]. Here “teddy bear” is one token. What is the sequence length?",
    options: [
      {
        text: "7 tokens",
        isCorrect: false,
      },
      {
        text: "8 tokens",
        isCorrect: false,
      },
      {
        text: "5 tokens",
        isCorrect: false,
      },
      {
        text: "6 tokens",
        isCorrect: true,
      },
    ],
    explanation:
      "Count the six pieces the tokenizer produced. “Teddy bear” contributes one token although it contains two words, and the period contributes a token of its own. The sequence length counts pieces in this input. The vocabulary is the full set of tokens the tokenizer can use.",
  },
  {
    id: "cme295-2026-lect1-q02",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "A subword tokenizer splits “reading” into “read” and “##ing”. The ## marker says that “ing” continues the same word. Which statements are true about this example?",
    options: [
      {
        text: "The two token IDs must be consecutive integers.",
        isCorrect: false,
      },
      {
        text: "The suffix shares a token position with “read” because they belong to one word.",
        isCorrect: false,
      },
      {
        text: "The vocabulary contains reusable units smaller than this word.",
        isCorrect: true,
      },
      {
        text: "The word occupies two token positions.",
        isCorrect: true,
      },
    ],
    explanation:
      "The tokenizer emits two pieces, each with its own position, even though the original text has one word. These smaller units can be reused in other words. Token IDs are vocabulary indexes, so the order of tokens in the text puts no constraint on whether their IDs are consecutive.",
  },
  {
    id: "cme295-2026-lect1-q03",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "Compare a tokenizer that uses whole words, one that uses individual characters, and one that learns reusable pieces of words. What advantages can the subword approach give?",
    options: [
      {
        text: "It can keep common words whole while splitting less common words into known pieces.",
        isCorrect: true,
      },
      {
        text: "A word missing from the vocabulary can still be represented if its pieces are known.",
        isCorrect: true,
      },
      {
        text: "It allows common roots or stems (for example, 'bear' in 'bear' and 'bears') to be shared.",
        isCorrect: true,
      },
      {
        text: "A learned piece spanning several characters can take one position instead of several.",
        isCorrect: true,
      },
    ],
    explanation:
      "Subword tokenization is a compromise between word-level and character-level tokenization. It can share reusable pieces across related words, reduce truly unseen tokens, and keep sequences shorter than pure character tokenization while still handling rare or morphologically varied words.",
  },
  {
    id: "cme295-2026-lect1-q04",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "Suppose a word tokenizer has no token for the misspelling “tedi”, but a character tokenizer knows every character in it. What follows when you switch to the character tokenizer?",
    options: [
      {
        text: "The sequence will generally need more token positions.",
        isCorrect: true,
      },
      {
        text: "Processing the same text may cost more because its token sequence is longer.",
        isCorrect: true,
      },
      {
        text: "The misspelling can be represented without a whole-word vocabulary entry.",
        isCorrect: true,
      },
      {
        text: "An unfamiliar word can reuse known character tokens.",
        isCorrect: true,
      },
    ],
    explanation:
      "Known characters can spell an unfamiliar or misspelled word, avoiding the need for that entire word to have a vocabulary entry. The tradeoff is longer sequences and less meaning carried by any one token; context processing must combine the characters into useful word-level information.",
  },
  {
    id: "cme295-2026-lect1-q096",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "A whole-word tokenizer represents “bear” and “bears” as two separate vocabulary entries. A subword tokenizer represents them as [bear] and [bear, ##s], where ##s continues the same word. Before adding positions or context, each token receives its learned lookup vector. What changes under the subword tokenizer?",
    options: [
      {
        text: "The two words reuse the lookup vector for “bear”.",
        isCorrect: true,
      },
      {
        text: "The plural can be represented even without a standalone vocabulary entry for “bears”.",
        isCorrect: true,
      },
      {
        text: "The two words now produce the same complete sequence of lookup vectors.",
        isCorrect: false,
      },
      {
        text: "Representing the plural still requires a separate learned row for the complete string “bears”.",
        isCorrect: false,
      },
    ],
    explanation:
      "In the subword case the base token “bear” has one vocabulary row shared by both words. The plural also uses its suffix row, so its full token sequence differs from the singular. A whole-word system can learn similar vectors for the two entries but does not share a row through the tokenizer in the way this split does.",
  },
  {
    id: "cme295-2026-lect1-q093",
    chapter: 1,
    difficulty: "hard",
    prompt:
      "A byte-pair encoding (BPE) tokenizer starts with characters. Its entire training corpus is “an” twice, “ant” three times, and “at” four times. Each training word begins as separate characters and merges never cross word boundaries. At each step, merge the most frequent adjacent pair everywhere it occurs, then recount. Which statements describe the first two merges?",
    options: [
      {
        text: "The second merge is a + t, with four occurrences.",
        isCorrect: true,
      },
      {
        text: "The first merge is a + n, with five occurrences.",
        isCorrect: true,
      },
      {
        text: "The second merge makes “ant” one token because “an” and “t” occur together five times.",
        isCorrect: false,
      },
      {
        text: "After two merges, “ant” is represented by the tokens “an” and “t”.",
        isCorrect: true,
      },
    ],
    explanation:
      "The two copies of “an” and three of “ant” give five a + n pairs. After that merge, only the three copies of “ant” contribute an + t. The four copies of “at” still contribute four a + t pairs, so a + t wins the second step and “ant” still uses two tokens.",
  },
  {
    id: "cme295-2026-lect1-q06",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "Two sequences already contain 5 and 8 tokens, counting any start and end markers. The shorter sequence is padded at the end to make an 8-token batch. Which statements are true?",
    options: [
      {
        text: "[PAD] denotes a batching placeholder rather than missing vocabulary content.",
        isCorrect: true,
      },
      {
        text: "The two rows still have 5 and 8 non-padding tokens, respectively.",
        isCorrect: true,
      },
      {
        text: "The shorter sequence receives three [PAD] tokens.",
        isCorrect: true,
      },
      {
        text: "An attention mask can prevent padding from affecting content representations.",
        isCorrect: true,
      },
    ],
    explanation:
      "Padding makes batch tensors rectangular without adding meaningful text. Three placeholders extend the shorter row, and masks let the computation distinguish those placeholders from content; [UNK] instead denotes an unrepresented vocabulary unit, while [EOS] marks a sequence boundary.",
  },
  {
    id: "cme295-2026-lect1-q070",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "A whole-word tokenizer knows “teddy” and “bear”, but has no entry for “tedi”. It substitutes [UNK] for each unknown word. Ignore start, end, and padding markers. How does it tokenize “tedi bear”?",
    options: [
      {
        text: "[UNK], [UNK]",
        isCorrect: false,
      },
      {
        text: "[UNK], bear",
        isCorrect: true,
      },
      {
        text: "teddy, bear",
        isCorrect: false,
      },
      {
        text: "[PAD], bear",
        isCorrect: false,
      },
    ],
    explanation:
      "The tokenizer replaces “tedi” with the designated unknown token and keeps “bear”, which is already in the vocabulary. It does not correct the spelling to “teddy”. Padding serves a different purpose: it makes sequences the same length for batching.",
  },
  {
    id: "cme295-2026-lect1-q095",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "Consider the misspelled phrase “tedi bear”. A word tokenizer outputs [UNK], bear. A character tokenizer emits one token for every character including the space. A subword tokenizer outputs the three tokens “te”, “di”, “bear”. Each model then adds one start and one end token. Which statements are true if the input limit is ten tokens including the markers?",
    options: [
      {
        text: "The word tokenizer fits the limit but loses the original spelling of “tedi”.",
        isCorrect: true,
      },
      {
        text: "The character input needs eleven token positions after adding both markers.",
        isCorrect: true,
      },
      {
        text: "The subword tokenizer fits and represents the misspelling with two known pieces.",
        isCorrect: true,
      },
      {
        text: "The subword input needs five positions after adding both markers.",
        isCorrect: true,
      },
    ],
    explanation:
      "There are nine characters including the space, so the character input grows to eleven positions. The three subword pieces grow to five, and the two whole-word tokens grow to four. The unknown token collapses the spelling into [UNK], whereas “te” and “di” still represent the spelling of the unfamiliar word.",
  },
  {
    id: "cme295-2026-lect1-q071",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "Two byte-pair encoding (BPE) tokenizers start with the same characters and have the same final vocabulary size. One is trained on English text. The other also sees a lot of French text. What can differ for a French sentence?",
    options: [
      {
        text: "Frequent adjacent pieces in French can occupy entries in the mixed-language vocabulary.",
        isCorrect: true,
      },
      {
        text: "The French sentence can take fewer tokens under the tokenizer that learned common French pieces.",
        isCorrect: true,
      },
      {
        text: "The equal vocabulary sizes force the same number of tokens for this sentence.",
        isCorrect: false,
      },
      {
        text: "The sentence can have different token boundaries even though the two vocabularies are the same size.",
        isCorrect: true,
      },
    ],
    explanation:
      "A vocabulary budget limits how many entries are learned, but it does not determine which entries are learned. BPE chooses merges from the frequencies in its training data. If the mixed corpus leads it to learn common French pieces, the same French sentence can be split into fewer or different tokens.",
  },
  {
    id: "cme295-2026-lect1-q094",
    chapter: 1,
    difficulty: "hard",
    prompt:
      "Two byte-pair encoding tokenizers have the same vocabulary size. On a benchmark, tokenizer A averages 100 tokens for an English input and 180 for a French input. Tokenizer B averages 120 for English and 140 for French. Your goal is to process the fewest tokens across many such inputs. Which statements are true?",
    options: [
      {
        text: "With four English inputs per French input, B still has the lower average because its French savings are larger than its English cost per input.",
        isCorrect: false,
      },
      {
        text: "With equal numbers of English and French inputs, A and B both average 140 tokens per input.",
        isCorrect: false,
      },
      {
        text: "With equal numbers of English and French inputs, B averages 130 tokens per input.",
        isCorrect: true,
      },
      {
        text: "With four English inputs per French input, A has the lower average token count.",
        isCorrect: true,
      },
    ],
    explanation:
      "For equal traffic, A averages (100 + 180)/2 = 140 and B averages (120 + 140)/2 = 130. With four English inputs per French input, A averages (400 + 180)/5 = 116 and B averages (480 + 140)/5 = 124. The preferred tokenizer depends on the mix of inputs because the two equally large vocabularies segment the languages differently.",
  },

  // One-hot vectors, Word2vec, and its context limitation. Slides 33–44 and 53.
  {
    id: "cme295-2026-lect1-q072",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "A toy vocabulary has six entries: [A, cute, teddy bear, is, reading, .]. Use that order to write a one-hot vector: the named token has a 1 and the other entries have 0. Which vectors are correct?",
    options: [
      {
        text: "“A” is (1, 0, 0, 0, 0, 0).",
        isCorrect: true,
      },
      {
        text: "“teddy bear” is (0, 0, 1, 1, 0, 0).",
        isCorrect: false,
      },
      {
        text: "“reading” is (0, 0, 0, 0, 0, 1).",
        isCorrect: false,
      },
      {
        text: "“cute” is (0, 1, 0, 0, 0, 0).",
        isCorrect: true,
      },
    ],
    explanation:
      "The vector has one component per vocabulary entry. “A” and “cute” use the first and second entries. “Teddy bear” is one entry in this toy vocabulary, so it uses just the third component. “Reading” uses the fifth component and the period uses the sixth.",
  },
  {
    id: "cme295-2026-lect1-q075",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "Suppose the unit-length embeddings for “teddy bear”, “soft”, and “book” are (1, 0), (0.8, 0.6), and (0, 1). Use dot product as the similarity score. What changes if these three tokens instead have distinct one-hot vectors?",
    options: [
      {
        text: "With distinct one-hot vectors, “teddy bear” still scores higher with “soft” than with “book”.",
        isCorrect: false,
      },
      {
        text: "With the learned vectors, “book” scores 0.8 with “teddy bear”.",
        isCorrect: false,
      },
      {
        text: "With the learned vectors, “teddy bear” scores 0.8 with “soft” and 0 with “book”.",
        isCorrect: true,
      },
      {
        text: "With distinct one-hot vectors, “teddy bear” scores 0 with both “soft” and “book”.",
        isCorrect: true,
      },
    ],
    explanation:
      "Multiply matching components and add. With the learned vectors, the dot products are 1 × 0.8 + 0 × 0.6 = 0.8 and 1 × 0 + 0 × 1 = 0. Distinct one-hot vectors have their single 1 at different indexes, so both comparisons give zero. Learned vectors can distinguish degrees of similarity.",
  },
  {
    id: "cme295-2026-lect1-q073",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "Take “A cute teddy bear is reading”, treating “teddy bear” as one token. Use the two tokens on either side of “teddy bear” as its context. How would Word2vec use this example?",
    options: [
      {
        text: "Skip-gram can use “teddy bear” to predict surrounding tokens such as “cute” and “is”.",
        isCorrect: true,
      },
      {
        text: "Continuous Bag of Words (CBOW) can predict “teddy bear” from A, cute, is, and reading.",
        isCorrect: true,
      },
      {
        text: "The sentence itself supplies training targets for both methods.",
        isCorrect: true,
      },
      {
        text: "Both methods use word prediction to learn vectors for use beyond the prediction exercise.",
        isCorrect: true,
      },
    ],
    explanation:
      "CBOW takes the surrounding tokens and predicts the center. Skip-gram reverses the direction: its input is the center and its targets come from the surroundings. These targets already exist in the text, and the prediction task trains the word embeddings as a byproduct.",
  },
  {
    id: "cme295-2026-lect1-q097",
    chapter: 1,
    difficulty: "hard",
    prompt:
      "A toy Word2vec-style network predicts the next token in “A cute teddy bear is reading”, with “teddy bear” treated as one token. It gives “cute” probability 0.4 after “A”, and gives “teddy bear” probability 0.2 after “cute”. A prediction contributes \\(-\\ln p\\) to the loss when the observed token gets probability \\(p\\). Which statements are true?",
    options: [
      {
        text: "Raising the probability of “teddy bear” after “cute”, while leaving the first prediction fixed, lowers the total loss.",
        isCorrect: true,
      },
      {
        text: "The predictions can train one shared network whose hidden vectors can later be used as embeddings.",
        isCorrect: true,
      },
      {
        text: "The example with input “cute” contributes the larger loss.",
        isCorrect: true,
      },
      {
        text: "The two losses add to \\(-\\ln(0.08)\\).",
        isCorrect: true,
      },
    ],
    explanation:
      "The observed targets are “cute” after “A”, then “teddy bear” after “cute”. Lower target probability means higher negative log loss, and the sum of negative logs equals the negative log of 0.4 × 0.2. Increasing the probability of the second observed target reduces its loss. The next-token predictions provide the training signal for the hidden word representations.",
  },
  {
    id: "cme295-2026-lect1-q076",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "A simple word-prediction network multiplies a one-hot vocabulary vector by a weight matrix with no bias to get a smaller hidden vector. A separate output layer predicts the next word. After training, how can you retrieve the compact learned vector for “cute”?",
    options: [
      {
        text: "Read the hidden layer after giving the network the one-hot input for “cute”.",
        isCorrect: true,
      },
      {
        text: "Take the model’s output probabilities after feeding it “cute”.",
        isCorrect: false,
      },
      {
        text: "Use the learned input-to-hidden weights associated with the vocabulary entry for “cute”.",
        isCorrect: true,
      },
      {
        text: "Use the one-hot target for “teddy bear” when that is the next word after “cute”.",
        isCorrect: false,
      },
    ],
    explanation:
      "A one-hot input picks out the weights from its active vocabulary entry to the hidden layer in this simple linear projection. Those weights give the compact learned representation. The next-word probabilities and the training label both live in vocabulary space and serve the prediction task.",
  },
  {
    id: "cme295-2026-lect1-q054",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "A Word2vec model uses a static embedding for each token. Which representation would it use for “bank” in “river bank” and “bank loan”?",
    options: [
      {
        text: "An attention output recomputed from the sentence containing bank.",
        isCorrect: false,
      },
      {
        text: "The recurrent hidden state after reading the prefix ending with bank.",
        isCorrect: false,
      },
      {
        text: "A vector recomputed from the words on both sides of bank in each sentence.",
        isCorrect: false,
      },
      {
        text: "A learned vocabulary row retrieved identically in river bank and bank loan.",
        isCorrect: true,
      },
    ],
    explanation:
      "A static embedding assigns one learned vector to a vocabulary entry, so both senses initially receive the same row. The other candidates use surrounding tokens or a prefix to compute the representation for that occurrence. A model may start with static lookup vectors and then contextualize them; the resulting hidden states are different objects from the original embedding row.",
  },

  // Recurrent sequence models and the translation bottleneck. Slides 45–55.
  {
    id: "cme295-2026-lect1-q16",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "A recurrent neural network (RNN) reads a sentence in order. At each step it combines the current token and the previous hidden state, which summarizes the prefix. Which statements follow?",
    options: [
      {
        text: "The same recurrent parameters can be reused at successive time steps.",
        isCorrect: true,
      },
      {
        text: "The previous state can carry information from earlier tokens.",
        isCorrect: true,
      },
      {
        text: "Reordering tokens can change the sequence of states.",
        isCorrect: true,
      },
      {
        text: "Computing a later state depends on the earlier state being available.",
        isCorrect: true,
      },
    ],
    explanation:
      "Recurrence carries information through a state that is repeatedly updated with shared parameters. This makes word order consequential and creates a sequential dependency in computation; unlike a static embedding average, the state evolves as the sequence is processed.",
  },
  {
    id: "cme295-2026-lect1-q079",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "Compare “The child hugged the teddy bear” with “The teddy bear hugged the child”. A bag-of-words representation averages the same static word vectors regardless of order. A recurrent network reads the words one by one. Which statements follow?",
    options: [
      {
        text: "The bag-of-words average encodes exactly which noun comes before “hugged”.",
        isCorrect: false,
      },
      {
        text: "The recurrent network can produce different final hidden states for the two sentences.",
        isCorrect: true,
      },
      {
        text: "The bag-of-words average is the same for both sentences.",
        isCorrect: true,
      },
      {
        text: "The recurrent network must produce the same state because both sentences use the same words.",
        isCorrect: false,
      },
    ],
    explanation:
      "Averaging is unchanged by a permutation, so the same word vectors give the same average. A recurrent state is updated in order: the state going into “hugged” can reflect which subject came before it. Sequential updates therefore allow a distinction that the unordered average discards.",
  },
  {
    id: "cme295-2026-lect1-q077",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "A recurrent neural network (RNN) makes a prediction at the end of a long sentence. During training, the gradient reaching the earliest steps gets very small as it passes backwards through many state updates. What is the most direct consequence?",
    options: [
      {
        text: "The forward calculation skips the first tokens and starts from the last token.",
        isCorrect: false,
      },
      {
        text: "Training gives earlier uses of the recurrent weights much stronger feedback than later uses.",
        isCorrect: false,
      },
      {
        text: "The prediction at the end stops receiving a gradient even at the output layer.",
        isCorrect: false,
      },
      {
        text: "Training has trouble learning how an early token should influence the final prediction.",
        isCorrect: true,
      },
    ],
    explanation:
      "This is the vanishing gradient problem. The prediction error can supply a useful gradient near the output, yet its contribution through early state updates can be tiny. The model still reads the early tokens during the forward pass. The problem is learning to preserve their influence over a long distance.",
  },
  {
    id: "cme295-2026-lect1-q078",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "A translation model based on a plain recurrent neural network struggles to remember a noun mentioned much earlier. What does a long short-term memory network (LSTM) add to help carry information forward?",
    options: [
      {
        text: "A separate cell state carried from step to step alongside the hidden state.",
        isCorrect: true,
      },
      {
        text: "A direct attention lookup over all source-token states.",
        isCorrect: false,
      },
      {
        text: "A second vocabulary distribution computed at each step and carried forward as memory.",
        isCorrect: false,
      },
      {
        text: "A position embedding that replaces every recurrent state update.",
        isCorrect: false,
      },
    ],
    explanation:
      "An LSTM is still recurrent. It adds a cell state alongside the hidden state to give information a better route across many steps. Directly looking back at source states is the attention approach. Positional embeddings and next-token distributions serve different purposes from the LSTM cell state.",
  },
  {
    id: "cme295-2026-lect1-q19",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "A plain recurrent translation model gives its decoder only the final source summary. A version with attention can look at the source states for individual tokens, including an early noun. What can the decoder do in the version with attention?",
    options: [
      {
        text: "It must pass the early noun through each later source state before it can use that noun’s state.",
        isCorrect: false,
      },
      {
        text: "The source state can contribute through its value representation.",
        isCorrect: true,
      },
      {
        text: "The decoder can access the distant source state without relying solely on the final recurrent summary.",
        isCorrect: true,
      },
      {
        text: "The weight assigned to that source state can vary across target positions.",
        isCorrect: true,
      },
    ],
    explanation:
      "Attention makes source states directly available at each target step and computes weights for the current query. The lookup path does not require a separate recurrent transition for each intervening source token, although the recurrent encoder may still have been used to construct those states.",
  },

  // Queries, keys, values, and how to combine heads. Slides 57–62, 76, 90–102.
  {
    id: "cme295-2026-lect1-q22",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "An encoder uses self-attention to build a new representation for “teddy bear” from tokens in its sentence. What do its query, keys, and values do?",
    options: [
      {
        text: "A query represents what a position is looking for.",
        isCorrect: true,
      },
      {
        text: "A key is compared with a query to determine a weight.",
        isCorrect: true,
      },
      {
        text: "A key supplies the vector that is mixed into the output once the weights are known.",
        isCorrect: false,
      },
      {
        text: "A value supplies information mixed into the output.",
        isCorrect: true,
      },
    ],
    explanation:
      "The query for “teddy bear” describes the information that position is looking for. Comparing it with each token’s key gives a score that helps set that token’s weight. The weighted sum then uses the value vectors. The key is used for matching, while the value contributes the actual content.",
  },
  {
    id: "cme295-2026-lect1-q080",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "The query for “teddy bear” is (2, 1). The key for “cute” is (1, 0) and the key for “reading” is (0, 1). Compare these two keys using query-key dot products, scaled by the same positive factor. Which statements are true?",
    options: [
      {
        text: "After softmax, “cute” receives more weight than “reading”.",
        isCorrect: true,
      },
      {
        text: "The unscaled score is 1 for “cute” and 2 for “reading”.",
        isCorrect: false,
      },
      {
        text: "Dividing both scores by the same positive factor reverses which token has the larger score.",
        isCorrect: false,
      },
      {
        text: "The unscaled score is 2 for “cute” and 1 for “reading”.",
        isCorrect: true,
      },
    ],
    explanation:
      "The dot product uses matching coordinates: the first key picks out 2, and the second picks out 1. Scaling by the same positive number preserves their order, as does exponentiation inside softmax. The resulting weights tell the head how strongly to use each token’s value vector.",
  },
  {
    id: "cme295-2026-lect1-q25",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "Each row of an attention score matrix holds one query’s scores against the available keys. The layer applies softmax across that row, then uses the result to combine the values. Which statements describe these weights and outputs before dropout?",
    options: [
      {
        text: "Each output row is a weighted average of value rows.",
        isCorrect: true,
      },
      {
        text: "The weights in a row sum to one.",
        isCorrect: true,
      },
      {
        text: "Each attention weight is nonnegative.",
        isCorrect: true,
      },
      {
        text: "Every column must also sum to one.",
        isCorrect: false,
      },
    ],
    explanation:
      "Row normalization makes each query distribute unit weight across the available keys, yielding a weighted average of their values. It does not normalize columns: one key can receive high attention from several queries, so column sums need not equal one.",
  },
  {
    id: "cme295-2026-lect1-q28",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "For one query and two keys, the scores entering softmax are \\(0\\) and \\(\\ln 3\\). Softmax exponentiates the scores, giving \\(1\\) and \\(3\\), then divides by their sum. Which statements describe the weights on the two value vectors?",
    options: [
      {
        text: "Adding 5 to both logits leaves the weights unchanged.",
        isCorrect: true,
      },
      {
        text: "The weights are (0, 1) because the larger logit wins.",
        isCorrect: false,
      },
      {
        text: "The second value receives three times the weight of the first.",
        isCorrect: true,
      },
      {
        text: "The weights are (0.25, 0.75).",
        isCorrect: true,
      },
    ],
    explanation:
      "Exponentiating gives unnormalized masses 1 and 3, so division by their sum yields one quarter and three quarters. A common additive shift cancels in softmax, while choosing the maximum with probability one would be a discrete selection rule rather than this weighted attention operation.",
  },
  {
    id: "cme295-2026-lect1-q24",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "One attention head builds an updated vector for “teddy bear” using two value vectors. It assigns weight 0.25 to the value for “teddy bear”, \\(v_1=(2,0)\\), and 0.75 to the value for “cute”, \\(v_2=(0,4)\\). What weighted sum does it return?",
    options: [
      {
        text: "\\((1.5,1)\\)",
        isCorrect: false,
      },
      {
        text: "\\((0.25,0.75)\\)",
        isCorrect: false,
      },
      {
        text: "\\((0.5,3)\\)",
        isCorrect: true,
      },
      {
        text: "\\((2,4)\\)",
        isCorrect: false,
      },
    ],
    explanation:
      "Attention forms a weighted sum of value vectors, giving 0.25(2,0)+0.75(0,4)=(0.5,3). Reversing the weights changes the result, adding unweighted values ignores compatibility, and returning the weights confuses the lookup coefficients with the retrieved content.",
  },
  {
    id: "cme295-2026-lect1-q23",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "One encoder self-attention head reads five tokens. Its query matrix \\(Q\\) and key matrix \\(K\\) each have shape \\(5\\times8\\). Its value matrix \\(V\\) has shape \\(5\\times6\\). Which shapes are correct for the score matrix and the head output?",
    options: [
      {
        text: "The attention output has shape \\(5\\times6\\).",
        isCorrect: true,
      },
      {
        text: "The attention output has shape \\(5\\times5\\).",
        isCorrect: false,
      },
      {
        text: "\\(QK^\\top\\) has shape \\(8\\times8\\).",
        isCorrect: false,
      },
      {
        text: "\\(QK^\\top\\) has shape \\(5\\times5\\).",
        isCorrect: true,
      },
    ],
    explanation:
      "Each query is compared with five keys, producing a five-by-five matrix of position scores. Multiplying its normalized rows by the five value rows returns one six-dimensional context vector per query; feature widths do not become the number of positions.",
  },
  {
    id: "cme295-2026-lect1-q083",
    chapter: 1,
    difficulty: "hard",
    prompt:
      "The English input is tokenized as [BOS], A, cute, teddy bear, is, reading, period, [EOS], with eight token positions. The position-aware input matrix \\(X\\) is \\(8\\times12\\). One attention head uses \\(4\\) features for each query and key and \\(6\\) for each value. Row vectors multiply the learned projection matrices on the right. Which shapes fit?",
    options: [
      {
        text: "The key projection \\(W_K\\) has shape \\(8\\times4\\).",
        isCorrect: false,
      },
      {
        text: "The query matrix \\(XW_Q\\) has shape \\(12\\times4\\).",
        isCorrect: false,
      },
      {
        text: "The value projection \\(W_V\\) has shape \\(12\\times6\\).",
        isCorrect: true,
      },
      {
        text: "The query projection \\(W_Q\\) has shape \\(12\\times4\\).",
        isCorrect: true,
      },
    ],
    explanation:
      "A projection maps each row from the model’s 12 features to the head’s feature width. Both the query and key projections are 12 by 4, and the value projection is 12 by 6. Multiplying all eight input rows keeps eight rows in the resulting matrices. Eight is a sequence length, not a dimension of the learned projection.",
  },
  {
    id: "cme295-2026-lect1-q084",
    chapter: 1,
    difficulty: "hard",
    prompt:
      "An encoder reads the four tokens [A, cute, teddy bear, is]. In its score matrix \\(QK^\\top\\), rows are queries, columns are keys, and both use that token order. It applies softmax across each row and then multiplies by \\(V\\). Which statements correctly read this calculation?",
    options: [
      {
        text: "The cell in row 3, column 2 compares the query for “teddy bear” with the key for “cute”.",
        isCorrect: true,
      },
      {
        text: "The score in row 2, column 3 uses the query for “cute” and the key for “teddy bear”.",
        isCorrect: true,
      },
      {
        text: "After softmax, the weight at row 3, column 2 multiplies the value for “cute” in the output for “teddy bear”.",
        isCorrect: true,
      },
      {
        text: "Row 3 gives four scores used to build the output at “teddy bear”.",
        isCorrect: true,
      },
    ],
    explanation:
      "A row answers a particular query, and a column identifies the key being scored for it. Row 3 therefore scores all four keys for “teddy bear”. Its second normalized score weights the second value, “cute”. Swapping row and column switches the roles of the tokens, so those scores need not be equal.",
  },
  {
    id: "cme295-2026-lect1-q33",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "In one self-attention calculation, you change the value vector for “cute” but leave every query and key unchanged. What happens in that calculation?",
    options: [
      {
        text: "The output can change at any position that gives “cute” nonzero weight.",
        isCorrect: true,
      },
      {
        text: "The attention weights stay fixed.",
        isCorrect: true,
      },
      {
        text: "The altered value changes the query-key score matrix in this same computation.",
        isCorrect: false,
      },
      {
        text: "The row softmax must be recomputed from value similarities.",
        isCorrect: false,
      },
    ],
    explanation:
      "The score matrix depends on queries and keys, so changing a value does not alter the already defined attention weights. It changes the weighted content delivered to queries that attend to that position; a later layer could then compute different queries or keys from the changed outputs.",
  },
  {
    id: "cme295-2026-lect1-q098",
    chapter: 1,
    difficulty: "hard",
    prompt:
      "Two encoder attention heads update the token “teddy bear”. Each reads “cute” and “reading” in that order. The first head uses weights (0.75, 0.25) and scalar values (4, 0). The second uses weights (0.25, 0.75) and scalar values (0, 4). The layer puts the two head outputs side by side. Its final projection maps (a, b) to (a + b, a − b). What vector leaves the projection?",
    options: [
      {
        text: "(6, 0)",
        isCorrect: true,
      },
      {
        text: "(3, 3)",
        isCorrect: false,
      },
      {
        text: "(2, 0)",
        isCorrect: false,
      },
      {
        text: "(4, 0)",
        isCorrect: false,
      },
    ],
    explanation:
      "The first head outputs 0.75 × 4 + 0.25 × 0 = 3. The second also outputs 3, because it gives weight 0.75 to its second value. Concatenation produces (3,3), then the projection returns (6,0). Averaging the weights first would give (4,0) after projection. Reversing the weights within both heads would give (2,0).",
  },
  {
    id: "cme295-2026-lect1-q31",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "Four attention heads each produce a \\(6\\times16\\) matrix: six token rows and 16 features per token. The layer places the four feature vectors for each token side by side, then projects to model width 64. Which statements describe the result?",
    options: [
      {
        text: "The concatenated output has shape 6 by 64.",
        isCorrect: true,
      },
      {
        text: "A 64 by 64 output matrix is compatible with that concatenation.",
        isCorrect: true,
      },
      {
        text: "The concatenated feature width is 16.",
        isCorrect: false,
      },
      {
        text: "The sequence length after concatenation is 24.",
        isCorrect: false,
      },
    ],
    explanation:
      "Concatenation joins head features for each position, so four widths of 16 become 64 while the six positions remain six. A 64-by-64 projection preserves that width; stacking positions instead would combine tokens rather than head features.",
  },

  // Adding positions and building the encoder. Slides 64–74 and 80–105.
  {
    id: "cme295-2026-lect1-q081",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "An encoder begins with the same learned lookup vector for “bear” wherever the token occurs. Before its first self-attention layer, what lets the model distinguish “bear” in position 2 from “bear” in position 5?",
    options: [
      {
        text: "Give “bear” a new token ID whenever a different word comes after it.",
        isCorrect: false,
      },
      {
        text: "Add the vector for each position to the corresponding token lookup vector.",
        isCorrect: true,
      },
      {
        text: "Use the same position vector for both occurrences and increase the number of attention heads.",
        isCorrect: false,
      },
      {
        text: "Reuse one position vector for “bear” at every index.",
        isCorrect: false,
      },
    ],
    explanation:
      "The original Transformer adds a vector for the sequence position to the token’s lookup vector. The word can keep the same vocabulary ID while its initial representation varies with its position. Reusing one position vector across the two occurrences or increasing the number of heads does not supply their missing position information.",
  },
  {
    id: "cme295-2026-lect1-q39",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "The token “cute” has lookup vector \\((1,2)\\), and its position has vector \\((3,-1)\\). The encoder input is formed by adding them coordinate by coordinate. What is the input vector at “cute”?",
    options: [
      {
        text: "\\((-2,3)\\)",
        isCorrect: false,
      },
      {
        text: "\\((3,-2)\\)",
        isCorrect: false,
      },
      {
        text: "\\((4,1)\\)",
        isCorrect: true,
      },
      {
        text: "\\((1,2,3,-1)\\)",
        isCorrect: false,
      },
    ],
    explanation:
      "Elementwise addition combines the corresponding coordinates, giving (1+3, 2-1)=(4,1). Concatenation would double the width, multiplication would give (3,-2), and subtraction would give (-2,3); the original additive construction preserves the embedding width.",
  },
  {
    id: "cme295-2026-lect1-q092",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "Compare two ways to add position information to token embeddings. One looks up learned vectors for positions 1 through 500. The other computes position vectors with fixed sine and cosine formulas. You need a position vector for token 700. Considering only how the position vector is obtained, which statement is true?",
    options: [
      {
        text: "Both methods already have a learned vector for position 700 because they use the same vocabulary.",
        isCorrect: false,
      },
      {
        text: "The learned table can reuse its last row and thereby uniquely identify every position above 500.",
        isCorrect: false,
      },
      {
        text: "The fixed formulas can produce a vector for position 700. The learned table needs a new entry or another rule.",
        isCorrect: true,
      },
      {
        text: "The fixed formulas cannot give a vector for an index they did not encounter in training.",
        isCorrect: false,
      },
    ],
    explanation:
      "A position lookup table indexes its stored rows by position, independently of the token vocabulary. A table with 500 rows cannot look up row 700. Fixed sine and cosine functions can be evaluated at new indexes. Assigning the same last row to all later positions loses their distinct identities, and obtaining a vector alone says nothing about model performance at that length.",
  },
  {
    id: "cme295-2026-lect1-q100",
    chapter: 1,
    difficulty: "hard",
    prompt:
      "The same token “bear” occurs twice in an English sentence. Consider the first encoder self-attention head. Both occurrences start with the same token lookup vector and may attend to all source positions. Compare the case with no positional input against the case with different position vectors added at the two occurrences. Which statements follow?",
    options: [
      {
        text: "Without positional input, the two occurrences start with identical query vectors.",
        isCorrect: true,
      },
      {
        text: "Without positional input, both queries compare with the same list of keys and produce the same head output.",
        isCorrect: true,
      },
      {
        text: "Adding different position vectors can let the two occurrences produce different query vectors.",
        isCorrect: true,
      },
      {
        text: "Adding different position vectors forces the queries to produce different outputs for every possible choice of projection matrices.",
        isCorrect: false,
      },
    ],
    explanation:
      "Shared projections map an identical token lookup vector to the same query. Both positions see the same key and value lists, so their weights and outputs agree. Adding distinct position information can make the inputs and queries differ. A particular learned projection can still discard the difference, so distinct positions do not guarantee different outputs.",
  },
  {
    id: "cme295-2026-lect1-q089",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "After encoder self-attention, each token has an updated vector with 12 features. The feed-forward network expands each vector to 48 hidden features, applies a nonlinear activation, and projects back to 12. Which statements describe this step?",
    options: [
      {
        text: "The hidden layer expands the sequence to 48 token positions.",
        isCorrect: false,
      },
      {
        text: "The feed-forward network returns a 12-feature output for each token.",
        isCorrect: true,
      },
      {
        text: "The network can refine information that self-attention has already brought in from other tokens.",
        isCorrect: true,
      },
      {
        text: "The activation lets the network learn a nonlinear transformation of a token’s features.",
        isCorrect: true,
      },
    ],
    explanation:
      "This network changes the number of features per token from 12 to 48 and then back to 12. Its nonlinear activation lets it do more than a single linear map. It processes each position separately, so it can refine information already mixed by self-attention without adding any positions.",
  },
  {
    id: "cme295-2026-lect1-q086",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "A residual connection adds the output of a sublayer \\(F(x)\\) to its input \\(x\\), before any normalization. For \\(x=(2,1)\\) and \\(F(x)=(-1,3)\\), which statements explain the operation?",
    options: [
      {
        text: "The summed vector has the same width as the input.",
        isCorrect: true,
      },
      {
        text: "A zero sublayer output would leave the input unchanged at the addition step.",
        isCorrect: true,
      },
      {
        text: "The input has a direct route to the sum without passing through the sublayer.",
        isCorrect: true,
      },
      {
        text: "The sum is \\((1,4)\\).",
        isCorrect: true,
      },
    ],
    explanation:
      "The residual adds matching coordinates, giving (2−1, 1+3) = (1,4) with the original width. Adding zero gives the same vector back. The identity branch passes the input straight to the sum, which also provides a direct path for gradients through a deep network.",
  },
  {
    id: "cme295-2026-lect1-q41",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "An encoder applies layer normalization to its token representations. What does this do, and why is it useful during training?",
    options: [
      {
        text: "It controls the scale of activations entering later computations.",
        isCorrect: true,
      },
      {
        text: "Its normalization statistics are computed across a token's hidden features.",
        isCorrect: true,
      },
      {
        text: "Its mean and variance are computed across token positions separately for each hidden feature.",
        isCorrect: false,
      },
      {
        text: "It can improve optimization stability.",
        isCorrect: true,
      },
    ],
    explanation:
      "Layer normalization computes its statistics over the hidden features of each token, then usually applies learned affine parameters. Controlling activation scale can stabilize optimization. Computing a separate statistic for each feature across token positions would normalize a different axis and would not be the stated per-token layer normalization.",
  },
  {
    id: "cme295-2026-lect1-q091",
    chapter: 1,
    difficulty: "hard",
    prompt:
      "For “A cute teddy bear is reading.”, the source tokenizer emits eight tokens including [BOS] and [EOS]. The original translation Transformer uses token embeddings of width 12, adds position vectors, runs its encoder layers, and starts the French decoder. Which statements trace the data correctly?",
    options: [
      {
        text: "Adding position vectors keeps that matrix at eight rows and 12 columns.",
        isCorrect: true,
      },
      {
        text: "The encoder produces one contextual representation per source token.",
        isCorrect: true,
      },
      {
        text: "The source embedding matrix has eight rows and 12 columns before self-attention.",
        isCorrect: true,
      },
      {
        text: "The decoder can use those encoder outputs when predicting the first French token from [BOS].",
        isCorrect: true,
      },
    ],
    explanation:
      "Each source token begins with one embedding row, and adding an equal-width position vector preserves the matrix dimensions. The encoder updates each row with context from the source sequence. The decoder begins its own sequence at [BOS] and uses cross-attention to read the encoded English rows for the first French prediction.",
  },

  // Decoder computation and generation. Slides 70–75 and 106–115.
  {
    id: "cme295-2026-lect1-q099",
    chapter: 1,
    difficulty: "hard",
    prompt:
      "The encoder has processed an English sentence. Compare two successive French decoder prefixes: [BOS], Un and [BOS], Un, ours. At each step, the last position is used to predict the next token. Compare cross-attention at those last positions in the same decoder layer with the same model weights. Which statements are true?",
    options: [
      {
        text: "The key and value matrices each gain one row because “ours” was added to the French prefix.",
        isCorrect: false,
      },
      {
        text: "The weights over the English source positions can differ between the query for “Un” and the query for “ours”.",
        isCorrect: true,
      },
      {
        text: "The new French position supplies a query based on its decoder state.",
        isCorrect: true,
      },
      {
        text: "The layer can reuse its projected keys and values from the English encoder outputs.",
        isCorrect: true,
      },
    ],
    explanation:
      "Cross-attention gets its queries from the decoder and its keys and values from the fixed source for a given layer. Growing the French prefix adds a target-side query position and can change which English positions are important. It does not add an English source position. Decoder self-attention is where the French token appears as an additional key and value.",
  },
  referenceQuestion(stanfordCME295Lecture1Questions, "cme295-lect1-q63"),
  {
    id: "cme295-2026-lect1-q37",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "In decoder cross-attention, the encoded English sequence has 7 tokens and the current French decoder input has 3 tokens. The score matrix has one row per query and one column per key. Which statements are true?",
    options: [
      {
        text: "The score matrix must be square if the query and key vectors have the same number of features.",
        isCorrect: false,
      },
      {
        text: "The score matrix has 3 rows and 7 columns.",
        isCorrect: true,
      },
      {
        text: "Queries come from the 3 target-side positions.",
        isCorrect: true,
      },
      {
        text: "Keys and values come from the 7 source-side representations.",
        isCorrect: true,
      },
    ],
    explanation:
      "Cross-attention compares target queries with source keys, so the two sequence lengths determine a rectangular three-by-seven score matrix. The feature dimensions must be compatible for dot products, but equal feature widths do not require equal source and target lengths.",
  },
  {
    id: "cme295-2026-lect1-q087",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "During translation training, the model processes this shifted French input: [BOS], Un, ours, lit. The four prediction targets, aligned with those inputs, are Un, ours, lit, [EOS]. At the position predicting “lit”, which decoder inputs does causal self-attention allow?",
    options: [
      {
        text: "Un, ours, lit",
        isCorrect: false,
      },
      {
        text: "[BOS], Un",
        isCorrect: false,
      },
      {
        text: "[BOS], Un, ours",
        isCorrect: true,
      },
      {
        text: "[BOS], Un, ours, lit",
        isCorrect: false,
      },
    ],
    explanation:
      "The prediction of “lit” sits at the input position for “ours”. That position can attend to itself and every earlier decoder input, including [BOS]. The input “lit” sits one position later and is hidden from this query. Otherwise training could use an answer that would be unavailable during generation.",
  },
  {
    id: "cme295-2026-lect1-q088",
    chapter: 1,
    difficulty: "hard",
    prompt:
      "A causal decoder uses the inputs [BOS], Un, ours. For the query at “Un”, the unmasked scores against those three keys are 0, 0, and 5. The decoder replaces forbidden scores with negative infinity before softmax. Which statements correctly describe the result?",
    options: [
      {
        text: "The output for “Un” is the average of the value vectors at [BOS] and “Un”.",
        isCorrect: true,
      },
      {
        text: "The weight at “Un” is 0 because causal attention only permits strictly earlier positions.",
        isCorrect: false,
      },
      {
        text: "The keys at [BOS] and “Un” each get weight 0.5.",
        isCorrect: true,
      },
      {
        text: "The key at “ours” has weight 0, even though its original score was highest.",
        isCorrect: true,
      },
    ],
    explanation:
      "The causal mask keeps the current position and earlier positions. It removes “ours” before softmax, so the two surviving scores of zero each yield half the weight. The output uses only those two value vectors. Hiding the diagonal would wrongly stop “Un” from attending to itself.",
  },
  {
    id: "cme295-2026-lect1-q085",
    chapter: 1,
    difficulty: "medium",
    prompt:
      "A translation Transformer attends to an English source of eight tokens and predicts the next French token from a target vocabulary of 10,000 entries. Compare cross-attention softmax for one decoder query with the final decoder softmax for that position. Which statements are true?",
    options: [
      {
        text: "The final softmax assigns one probability to each of the 10,000 possible next tokens.",
        isCorrect: true,
      },
      {
        text: "The cross-attention weights sum to 1 over the 10,000 target vocabulary entries.",
        isCorrect: false,
      },
      {
        text: "The cross-attention weights sum to 1 over eight English source positions.",
        isCorrect: true,
      },
      {
        text: "The final softmax assigns one probability to each of the eight English source positions.",
        isCorrect: false,
      },
    ],
    explanation:
      "Cross-attention softmax answers how much to use from each source position, so it normalizes over the eight source keys for that query. The final projection and softmax instead predict a token, so they work over the 10,000 target vocabulary entries. The same softmax operation normalizes two different sets of scores.",
  },
  {
    id: "cme295-2026-lect1-q50",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "A Transformer encodes “A cute teddy bear is reading.” and starts the French decoder with [BOS]. The decoder predicts “Un” first and eventually predicts [EOS]. Which statements trace this translation?",
    options: [
      {
        text: "The output distribution at each step ranges over the target vocabulary.",
        isCorrect: true,
      },
      {
        text: "After predicting “Un”, the decoder uses [BOS] followed by “Un” to predict the next token.",
        isCorrect: true,
      },
      {
        text: "The encoded source can be reused across target steps.",
        isCorrect: true,
      },
      {
        text: "The number of generated target tokens must equal the source token count.",
        isCorrect: false,
      },
    ],
    explanation:
      "Generation extends the prefix one predicted token at a time while repeatedly conditioning on the encoded source. The vocabulary is the set of possible next tokens, and [EOS] supplies a stopping decision; translation can legitimately use a different number of tokens than the source.",
  },

  // Dropout and label smoothing. Slides 77–78.
  {
    id: "cme295-2026-lect1-q090",
    chapter: 1,
    difficulty: "easy",
    prompt:
      "A network relies heavily on a few hidden units during training. To encourage better generalization, the trainer adds dropout. What changes during training?",
    options: [
      {
        text: "The same unit can be used on one training pass and dropped on another.",
        isCorrect: true,
      },
      {
        text: "Some hidden activations are randomly set to zero.",
        isCorrect: true,
      },
      {
        text: "Other units still learn when a frequently used one is temporarily dropped.",
        isCorrect: true,
      },
      {
        text: "Units chosen for dropout are permanently deleted from the network after their first drop.",
        isCorrect: false,
      },
    ],
    explanation:
      "Dropout temporarily masks a random subset of activations on a training pass. A unit can participate again on later passes, so the network has to keep working with different subsets of features. Permanently removing chosen units would change the model itself rather than apply this training regularizer.",
  },
  referenceQuestion(stanfordCME295Lecture1Questions, "cme295-lect1-q33"),
];
