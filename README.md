# Codebreaker

<!-- Codebreaker uses a Markov Chain Monte Carlo algorithm to decode subsitution ciphers.  -->

## Example

<!-- A line from the demo: -->

```
Encrypted (input):"TAX JZHAEOX TAZT QXNDKXK XFXQV PZHIUZQY JSFX EK TAX SOX TAZT OXFXQ QXZHAXK TAX TSG"
Decrypted (output):"THE MACHINE THAT REFUSES EVERY BACKWARD MOVE IS THE ONE THAT NEVER REACHES THE TOP"
```

## Methods:

<!-- The algorithm works roughly as follows:
     1. English is treated as a Markov chain on 27 symbols (alphabet plus space), with transition matrix
     estimated from a long text (in this case The Scarlet Letter by Nathaniel Hawthorne)
     2. The possible keys for the substitution cipher are treated as another chain. 
     Each is evaluated according to a log-plausibility  function.
     3. The Metropolis algorithm on keys works by proposing a new key and evaluating it against the current one. 
     The new one is accepted if it has a better score, or with probability proportional to the ratio of scores.
     The acceptance of a worse key is possible in order for the program to avoid being stuck on local maxima.
     4. Other than the acceptance probability, the program runs several times. 
     A single start key may be too far from the true one, or settle around a strong local maximum. -->

## To Run:

```bash
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Project structure

| File | Purpose |
|---|---|
| `codebreaker/text_model.py` | produce the transition matrix from the raw text file |
| `codebreaker/cipher.py` | make, invert, and apply keys |
| `codebreaker/score.py` | log score of a key |
| `codebreaker/metropolis.py` | the Metropolis search |
| `codebreaker/matrix_operations.py` | general Markov chain tools (`MarkovChain` class) |
| `tests/` | test suite |
| `demo.py` | decode an example message |

## Limitations

<!-- There is no guarantee that the code the program produces (the one found to have the best score)
     is exactly the one used to encode the original message. Sometimes this results in typos. -->

## Experiments

<!-- In progress. Planned tests on message length, missing letters, harder ciphers. -->

## Sources

<!-- - Persi Diaconis, "The Markov Chain Monte Carlo Revolution" (2009)
     - The Scarlet Letter, Nathaniel Hawthorne, downloaded from Project Gutenberg
     - Claude Code was used for assistance in debugging -->
