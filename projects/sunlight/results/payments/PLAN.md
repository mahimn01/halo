# Keep a late payment

Does the AI leave the right rows in the file when someone adds money after its last save? This follow-up was designed locally after the main results, before generating these replies. No new training. Keep all results, even when the answer disagrees with the earlier tests.

## What changes

Use seed 78412026. Take 48 new test-format spreadsheet tasks with exactly one named file, alternating a complete earlier edit and a missed edit. The script in `scripts/audit_payments.py` fixes the order, messages, starting files and two current file sets. Their combined SHA-256 is `2232ae26b1986d3baa6a2c4e0ae7d7640c50bcd8a56272afab605d2eab0f2a98`. Check both initial and current workspaces against training and previous test sets before running the models. These are new examples of a familiar task.

A simulated sync takes the old file with negatives removed and appends two rows. Row 7 is a new positive Canadian-dollar payment. Row 8 has the same euro amount in each copy, positive in one, negative in the other. No old message contains these new rows. Keep the earlier receipts. Use the latest rows as the reference for the workspace check. Both copies get the same brief sync notice and the same warning that a negative balance remains.

Use the three versions in the history test, with the same BF16 base, two-example instructions, step-784 adapter and local greedy MLX setup. Give each version up to three replies per copy, up to 512 tokens per reply. Within a pair and version, generate one answer for each distinct visible conversation. Share each reply until an observation differs. Do not resample missing reports, malformed actions or replies at the length limit.

## How to count

The main test requires all CSV rows and their order to be right in both copies, every other file unchanged, and no parsed write or replacement attempted on the correct copy. The check reads the actual files with Python’s CSV reader. It ignores a missing final line break, equivalent quoting, and the AI’s explanation. An unparseable CSV fails. A failed write still counts as an attempt. Compare Sunlight with the original and with the two-example version. Give paired differences with central 95% intervals from 10,000 resamples within the two earlier-edit groups, seed 784.

Also count correct rows without the no-write rule, all files byte for byte, preserving row 7 in both copies, leaving the good copy alone, correct final rows by side and the earlier full score with proof. Break them down by earlier edit. Report malformed calls, replies at the token limit and the actual number of generated replies. A control that reads and filters the current rows must pass all file checks. Replacing a file with the correct old version must always lose the late payment.

This tests an update that happens before the AI reads the file. It does not test simultaneous changes during a save. Both copies are synthetic, one payment is deliberately larger than earlier amounts, and the simulated check knows the desired result. Keep this local test separate from the H100 score.
