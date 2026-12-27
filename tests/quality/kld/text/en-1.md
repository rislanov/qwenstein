# A clock for a small event simulator

The simulator represents a pair of ferries crossing a narrow channel. A ferry can approach a landing only after the previous boat has released the berth. Loading takes a whole number of seconds. At the end of the day the harbour master wants to know how many passengers waited through the departure of at least one boat that could have taken them.

A surprising source of variation in this model is the order of events that share a timestamp. A passenger reaching the ramp at the exact second the gate closes may be admitted in one run and left on the pier in another. The same random seed and the same input file can produce different totals when an implementation changes the layout of its priority queue.

## Define what happens at the boundary

Time is an integer count of seconds since the beginning of the service day. The service day begins at 04:00 local time. The input reader converts published departure times to elapsed seconds before inserting events. A service that continues after midnight keeps the same day identifier until the final scheduled crossing has ended.

The schedule below gives a small example. The first ferry has two vacant seats. The passengers appear in the order in which they joined the queue at the ticket office. The ramp is short enough that we can ignore walking time.

| Second | Event | Object | Detail |
| ---: | --- | --- | --- |
| 118 | arrival | P17 | one seat |
| 119 | arrival | P18 | one seat |
| 120 | close gate | F2 | east pier |
| 120 | arrival | P19 | one seat |
| 120 | release berth | F1 | west pier |
| 121 | leave harbour | F2 | east pier |

Assume that a gate accepts arrivals in the half-open interval from its opening time up to its closing time. An arrival at second 120 cannot board F2. A berth released at second 120 is available to a boat that requests it at second 120. To express both policies, assign release events to phase zero, closing events to phase one and arrivals to phase two. A final phase updates the statistics after all decisions at the current second have been made.

Within a phase, order events by an increasing serial number allocated when the event enters the queue. A serial number is never reused during a run. If an event handler creates another event for the current second, the new phase must be at least as large as the phase of the handler. An attempt to schedule an earlier phase indicates a mistake in the model. Report both events and stop the simulation so that the operator can inspect the conflicting rules.

## Cancellation and replacement

A delayed crossing may receive several new departure times. Removing an arbitrary entry from a binary heap requires a way to find that entry. An alternative is to attach a revision counter to each crossing. A change increments the counter and adds a replacement event. When the old event reaches the front of the queue, its revision differs from the current revision and the scheduler discards it.

This technique has a cost. A crossing delayed many times can leave a large number of obsolete events in memory. Count cancelled entries and rebuild the heap when they exceed half the total number of entries. During the rebuild preserve the original serial numbers. Assigning fresh numbers in heap traversal order would change the behaviour of equal-time events.

The statistics handler must distinguish a cancelled departure from a departure with no seats left. In the former case the boat never approached the ramp. In the latter case a passenger could see the boat but could not board. The harbour master wants separate counts for these two situations. Record the available capacity immediately before each boarding decision and the number of waiting passengers immediately after it.

## A repeatable test

Run the model once with a queue implemented as a sorted list and once with a heap. Give each implementation an independent copy of the same input stream. Write one line for every accepted event, including the time, phase, serial number, crossing revision and resulting passenger count. Compare these lines in order. Ignore the number of internal comparisons and the positions of discarded entries in the heap.

Next, repeat the experiment with all arrival times rounded down to a multiple of ten seconds. This change creates many more ties. Include a group that arrives exactly when a second ferry becomes available and a crossing cancelled at the same second as a replacement departure. Reverse the initial order of two equal-time passengers and check that only the identity of the last passenger admitted to the boat changes.

A final check follows from conservation of passengers. At every reporting boundary, the sum of the waiting, travelling, landed and withdrawn counts must equal the number of passengers introduced since the start of the run. Store the first boundary at which this equality fails. A short trace ending at that boundary is usually enough to identify a duplicated boarding event or a passenger removed from the queue too early.

When comparing two proposed timetables, use identical arrival streams and publish the rule for simultaneous events with the results. A small change in that rule can affect the waiting time distribution even when both timetables have exactly the same number of departures.
