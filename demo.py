from pathlib import Path
import numpy as np
from codebreaker import text_model as tm
from codebreaker.cipher import apply_key
from codebreaker.metropolis import crack

SECRET = """
WAIOTJHPNJHEAIS RAP KJBQ VPSH YTAXQI J WAGQ DEHK J FJTXAB WKJEI IAYAGR
HANG RAPT ZTAOTJF DKJH J DATG ES AT HKJH HKES FQSSJOQ DJS DTEHHQI EI
QIONESK YR SAFQAIQ SEHHEIO JH HKQ AHKQT QIG AC J DETQ EH AINR XIQD KAD
ACHQI AIQ NQHHQT CANNADS JIAHKQT EI JI ANG IABQN JYAPH J DAFJI J
FEIESHQT JIG J ZEQWQ AC TQG WNAHK CTAF HKJH EH WNEFYQG HKTAPOK J SZJWQ
AC XQRS NJTOQT HKJI HKQ IPFYQT AC SHJTS EI HKQ BESEYNQ PIEBQTSQ AIQ
SFJNN SDJZ JH J HEFQ JIG EH DJS DENNEIO HA HJXQ J DTAIO SHQZ DKQIQBQT
HKJH SHQZ DJS IAH HAA WASHNR TQFQFYQT HKJH DKQI RAP IQLH CQQN SHPWX HKQ
FJWKEIQ HKJH TQCPSQS QBQTR YJWXDJTG FABQ ES HKQ AIQ HKJH IQBQT TQJWKQS
HKQ HAZ IAD OA JIG CEIG J KJTGQT WEZKQT YQWJPSQ HKES AIQ IQBQT SHAAG J
WKJIWQ
"""

raw = Path("data/Scarlet_Letter.txt").read_text(encoding="utf-8")
book = tm.clean_text(tm.strip_gutenberg(raw))
M = tm.transition_matrix(tm.pair_counts(tm.encode(book)))

ciphertext = tm.clean_text(SECRET)
result = crack(ciphertext, M, n_steps=5000, n_restarts=5, rng=np.random.default_rng())
print(f"log score: {result.best_score:.0f}")
print(apply_key(ciphertext, result.best_key))