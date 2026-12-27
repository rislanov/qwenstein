# When a compressed index is slower to read

A library keeps an alphabetical catalogue of field recordings. Each entry contains a place name, a date, the initials of the observer and an offset into a file of notes. Visitors usually enter the first few letters of a place name. The catalogue returns the first twenty matches in the order printed in the original notebooks. On a busy day many visitors look for the same small group of islands.

A developer proposed storing each name as a common prefix length followed by the remaining letters. Consecutive names often begin with the same word. Removing that word from all but the first name saved space in a trial file. The trial measured how long it took to read the entire file in order. It said very little about the time a visitor would spend waiting for the first page of matches.

## A block with four entries

Consider the following records after sorting by a separate search key. The first integer in each row gives the number of bytes copied from the previous key. The second gives the number of new bytes. The last column is an independent record number. All four names in this example use the basic Latin alphabet.

| Copy | Append | Suffix | Record |
| ---: | ---: | --- | ---: |
| 0 | 10 | north bank | 517 |
| 6 | 3 | bay | 103 |
| 6 | 4 | cape | 202 |
| 6 | 5 | creek | 811 |

To reconstruct the third key, copy the first six bytes of the second key and append four bytes. The copied prefix includes a space. A verifier can check that the prefix length fits the previous key and that the suffix fits the remaining block. The verifier must also bound the size of the reconstructed key before allocating a buffer.

A random lookup presents a different problem. A reader that jumps straight to the third entry needs a previous key. In a long block the chain of dependent reads can extend all the way to the first entry. One way to place a bound on the work is to store a complete key every sixteen entries. A directory at the end of the block holds the byte offset of each complete key. The reader searches the directory, then scans a small interval in order.

## Measuring the trade

For the experiment, write the same sorted sequence into three files. Use a complete key every four, sixteen and sixty-four records respectively. Keep the block size, record number encoding and file alignment identical. Draw one list of queries before opening any of the files. Preserve the list and the expected record numbers so that another reader can check the result.

Split the queries into three groups. The first group consists of successful lookups near the beginning of a block. The second consists of successful lookups near the end. The third contains keys that sort between two existing keys. Include a separate query that sorts after the final key in the catalogue. An implementation that reads the next block unconditionally may fail only on that last query.

For each lookup, count the number of directory comparisons, reconstructed keys, bytes fetched from the file and pages touched in memory. Measure time from the arrival of the request until the last record number has been placed in the response buffer. Exclude the time spent formatting the results for display. Repeat the measurement with the file already in memory and after reading a different file large enough to change the cache contents.

Suppose a complete key occupies thirty bytes on average and a compressed key occupies nine. Each additional directory entry costs four bytes. With a sixteen-record interval, the space attributable to one complete key and its directory entry is spread over sixteen records. With a four-record interval the reader reconstructs fewer keys but spends a larger fraction of the file on directory entries. Calculate these costs using the actual lengths of the keys in each block. Names from one island may be much longer than names from another.

## Checking the order of the results

The record number belongs to the original notebook. Sorting keys for storage changes the order in which matching entries are encountered. If twenty-seven names share a prefix, stopping after the first twenty matches may exclude the earliest notebook record. Collect every matching record number, select the smallest twenty and compare the result with a direct scan of the notebook.

There is a further complication when the search key uses folded accents. Two place names may map to the same sequence of bytes. The catalogue must retain both original spellings and must give each record a stable position within the group. A query for the full folded key should span every block that contains that key, including a block whose first directory entry is identical to the final key in the preceding block.

At the end of the trial, report the distribution of lookup times for each group alongside the size of each index. State how many queries required a second block. A smaller file can improve performance for visitors who search many different islands while making a repeated search within one island slower. A useful choice of interval depends on the observed mix of requests and the memory available to the reader.
