# How the data behaves

## Prices

- Tiingo daily bars are the source: raw OHLCV, `divCash`, `splitFactor`. Vendor `adjClose` is
  rewritten after every dividend and split, so it is never an input.
- Adjustment is a forward total-return index built only from actions dated on or before
  each session. Research returns use it. Trading, price filters and dollar volume use raw
  prices and raw volume.
- A nonzero dividend or a split in new rows means that ticker's whole history is fetched
  again.
- Rolling windows count sessions, not calendar days. All panels share one exchange calendar.
- History starts 2004-01-01. The membership record is materially incomplete before that.

## Full files and development files

A release in `data/cache/panels/` and the downloaded factor file run up to the day they were
made, so they hold closed dates. So does the membership table. `python -m data.publish` cuts all
three at 2021-12-31 into one new directory in `data/cache/development/`, without the names that
joined the index later or have no price by then. It is the only code that opens the full files after they
are built, and it scores nothing. Everything else opens only the development files. It looks in
the footer of each file for the last date, and refuses a later one before it hashes or reads.

## Things Tiingo does that will hurt you

- **Dead stocks keep printing.** After a name stops trading, its last close repeats with
  volume 0, sometimes for years. Zero volume with an unchanged close ends the price history.
- **Symbols are current, history is not.** ACE is under CB, KFT under MDLZ, TSO under ANDV.
  Use the dated symbol map. Class shares need a dash: `BRK-B`.
- **Tickers are reused.** BEAM, ADCT and APC now belong to other companies. Check the issuer
  name. When unsure, exclude the interval.
- **Metadata is not a delisting signal.** Some symbols return 404 there and full prices.

## Three masks, three questions

| Mask | Question | Used by |
|---|---|---|
| valid | Is this bar a real price of this company? | everything |
| eligible | Was it in the index, with known sector and enough liquidity, at close t? | ranking and scoring |
| tradable | Can it be bought, sold or shorted today, and how much? | the book |

A price that is valid stays in the panel after the name leaves the index, so a held position
can be valued and closed and long windows stay complete.

## Membership and sectors

- Membership is rebuilt backwards from the Wikipedia change table: 501-511 names a day from
  2004 to 2021. 502 of 880 intervals start at the 2004 floor, not at a real join date.
- Sectors change over time. In September 2018 Communication Services was created; the 26
  moves are in `gics_2018_restructure.csv`.
- 354 of 857 sector labels are `suggested_unverified`. SEC codes are suggestions only. A wrong
  sector is worse than a missing one, because nothing reveals it.
- VIX is the CBOE daily file. Factors are Ken French's daily files, which are revised: store
  the download date and hash with every result.

## Not modelled

Delisting returns, true point-in-time identifiers, borrow availability. Say so beside any
strategy number.
