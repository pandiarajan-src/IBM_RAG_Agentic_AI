// Runs before every test file.
//  1. Adds readable assertions such as expect(el).toBeInTheDocument().
//  2. Cleans up the rendered page after each test, so tests cannot see each other's leftovers.
import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

afterEach(cleanup);
