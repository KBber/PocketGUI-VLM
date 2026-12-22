package dev.pocketgui.bridge;

/**
 * Minimal XML attribute writer with no Android dependencies, so it can be tested on a desktop JVM.
 *
 * Escaping follows what `uiautomator dump` produces: markup characters become entities, line breaks and
 * tabs become numeric references (a literal one would be normalised to a space by the parser), and
 * anything that is not a legal XML 1.0 character becomes '.'.
 */
final class XmlOut {
    private final StringBuilder sb;

    XmlOut(int capacity) {
        sb = new StringBuilder(capacity);
    }

    XmlOut raw(String s) {
        sb.append(s);
        return this;
    }

    XmlOut attr(String name, CharSequence value) {
        sb.append(' ').append(name).append("=\"");
        escape(value);
        sb.append('"');
        return this;
    }

    XmlOut attr(String name, boolean value) {
        sb.append(' ').append(name).append(value ? "=\"true\"" : "=\"false\"");
        return this;
    }

    XmlOut attr(String name, int value) {
        sb.append(' ').append(name).append("=\"").append(value).append('"');
        return this;
    }

    @Override
    public String toString() {
        return sb.toString();
    }

    private void escape(CharSequence cs) {
        if (cs == null) {
            return;
        }
        final int n = cs.length();
        for (int i = 0; i < n; i++) {
            final char c = cs.charAt(i);
            switch (c) {
                case '&':
                    sb.append("&amp;");
                    break;
                case '<':
                    sb.append("&lt;");
                    break;
                case '>':
                    sb.append("&gt;");
                    break;
                case '"':
                    sb.append("&quot;");
                    break;
                case '\n':
                    sb.append("&#10;");
                    break;
                case '\r':
                    sb.append("&#13;");
                    break;
                case '\t':
                    sb.append("&#9;");
                    break;
                default:
                    if (Character.isHighSurrogate(c)) {
                        if (i + 1 < n && Character.isLowSurrogate(cs.charAt(i + 1))) {
                            sb.append(c).append(cs.charAt(++i));
                        } else {
                            sb.append('.');
                        }
                    } else if (isInvalid(c)) {
                        sb.append('.');
                    } else {
                        sb.append(c);
                    }
            }
        }
    }

    /** Unpaired surrogates, C0/C1 controls and non-characters. */
    private static boolean isInvalid(char c) {
        return c < 0x20
                || (c >= 0x7F && c <= 0x84)
                || (c >= 0x86 && c <= 0x9F)
                || Character.isLowSurrogate(c)
                || (c >= 0xFDD0 && c <= 0xFDDF)
                || c == 0xFFFE
                || c == 0xFFFF;
    }
}
