package dev.pocketgui.bridge;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;

/**
 * Desktop-JVM harness for XmlOut, driven by tests/test_a11y_bridge.py.
 * Each stdin line is one string as hex UTF-16 code units (so unpaired surrogates survive the pipe);
 * stdout is a hierarchy document with one node per line of input.
 */
public final class XmlOutHostTest {
    public static void main(String[] args) throws Exception {
        final BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.US_ASCII));
        final XmlOut out = new XmlOut(1024);
        out.raw("<?xml version='1.0' encoding='UTF-8' standalone='yes' ?><hierarchy").attr("rotation", 0).raw(">");
        String line;
        while ((line = in.readLine()) != null) {
            final StringBuilder s = new StringBuilder();
            for (int i = 0; i + 4 <= line.length(); i += 4) {
                s.append((char) Integer.parseInt(line.substring(i, i + 4), 16));
            }
            out.raw("<node").attr("text", s).attr("clickable", true).raw("></node>");
        }
        out.raw("</hierarchy>");
        final PrintStream stdout = new PrintStream(System.out, false, "UTF-8");
        stdout.print(out.toString());
        stdout.flush();
    }
}
