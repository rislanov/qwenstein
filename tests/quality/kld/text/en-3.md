# Reading a counter across a network interruption

A museum has four entrances. Each entrance has a turnstile with a mechanical counter and a small computer that reads the counter once per minute. A central display shows the total number of visitors admitted during the current exhibition. A loss of network service should delay the display without changing the total number of admissions.

The mechanical counter has four decimal wheels. After the reading 9999 it returns to 0000. The computer stores a local sequence number, a clock reading and the four digits reported by the sensor. A replacement counter can be installed during opening hours. The technician records the final value of the old counter and the starting value of its replacement.

## Working with differences

If two consecutive readings belong to the same counter and the number of admissions between them is known to be less than ten thousand, the difference is unique. Subtract the previous value from the current value. When the result is negative, add ten thousand. A negative difference on its own provides no evidence that a counter has been replaced.

Consider these five messages from a single entrance. All timestamps refer to the clock on the local computer. The delivery order in the last column is the order in which the central display received the messages.

| Sequence | Time | Counter | Reading | Delivery |
| ---: | --- | --- | ---: | ---: |
| 703 | 09:13 | H4 | 9981 | 1 |
| 704 | 09:14 | H4 | 9994 | 3 |
| 705 | 09:15 | H4 | 0008 | 2 |
| 706 | 09:16 | H4 | 0016 | 5 |
| 707 | 09:17 | H4 | 0025 | 4 |

The four increments are 13, 14, 8 and 9. The total increase is 44. A reader that processes messages in delivery order might interpret the delayed reading 9994 as a very large positive increase. The reader needs a policy for gaps in the sequence as well as a rule for counter rollover.

## Limits on a missing interval

The narrowest part of the entrance admits at most one visitor every two seconds. During a gap of five minutes the counter can advance by at most 150 positions. A calculated increment of 240 would therefore indicate a sensor error, a timing problem or an unrecorded replacement. During a gap of eight hours the upper bound rises to 14,400. A difference of 800 could represent either 800 or 10,800 admissions. No arithmetic on the two endpoint readings can distinguish these cases.

The central display maintains a contiguous interval of verified messages for each entrance. A message beyond the end of that interval goes into a small pending table. When the missing sequence arrives, the reader processes the newly contiguous messages in order. An exact duplicate has no effect. Two messages with the same entrance, counter and sequence number but different readings require investigation. Keep both copies and show the time of the last verified update.

The local computer retains a message until the central reader has acknowledged a contiguous range that includes it. An acknowledgement contains the entrance identifier, the counter installation number and the last accepted sequence number. Replacing a counter creates a new installation number even if the replacement has been used at the same entrance before.

## Testing a daily report

Start the test with an empty pending table and a known reading at each entrance. Deliver the five example messages in every possible order. After the final delivery the display must show the same increase in every run. Repeat the experiment with a second copy of message 705 inserted at each possible position. Compare the final value, the sequence number in the acknowledgement and the number of messages left in the pending table.

Next, interrupt the network immediately after a counter is removed. Store the final reading on the local computer and install the new counter with a starting value of 120. Deliver the first message from the new installation before the removal record. The display may indicate that the entrance is waiting for reconciliation. It must never add the difference between the starting value of the new installation and the last reading of the old one.

The exhibition closes at six in the evening. A message sent before closing may arrive the following morning. Reports for the previous day should carry a revision number so that the late correction can be identified when the accounts are reconciled. Preserve the time of observation separately from the time of delivery. A technician inspecting a discrepancy will need both values to determine which daily total was affected.

Finally, compare the sum of the verified increments with the independently recorded total from the entrance staff. Record the number of unresolved intervals and the upper bound on their possible contribution. A display that shows a range during an interruption can be more useful than a single precise number that silently omits one entrance. The report should identify which counters contributed to that range and when each one last delivered an uninterrupted series of readings.
