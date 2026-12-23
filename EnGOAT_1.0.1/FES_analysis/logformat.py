"""
Line formats of the EnGOAT log (output.log and the EnGOAT output panel), shared by all sections:

    >>> SECTION <<<                                     section header, followed by a line of dashes
    Label:                                   value unit  kv(): values right-aligned at column 56
    Label:                    (   x.xxx,    y.yyy,    z.zzz)   xyz(): ends at the same column
    ...
    Section done in 0.12 s                              closing line, then an empty line
"""
LINE = "-" * 80


def header(logger, title):
    logger.info(f">>> {title} <<<")
    logger.info(LINE)


def kv(logger, label, value, unit=""):
    """One 'label   value unit' line"""
    logger.info(f"{label:<25} {value:>30}" + (f" {unit}" if unit else ""))


def xyz(logger, label, values, fmt=".3f"):
    """One 'label   (x, y, z)' line"""
    logger.info(f"{label:<25} ({values[0]:>8{fmt}}, {values[1]:>8{fmt}}, {values[2]:>8{fmt}})")


def done(logger, text, seconds):
    """Closing line of a section"""
    logger.info(LINE)
    logger.info(f"{text} in {seconds:.2f} s")
    logger.info("")
